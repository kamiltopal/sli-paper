"""Clean Weather target-only fixed-compute sensitivity; not a full historical replay."""
from __future__ import annotations
import argparse, hashlib, json, math, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
VERSION='phase26c_weather_clean_fixed_compute_v1'
CLEAN_SHA='84a7b347281e68267038340d0a74e80a54f27b2f267efb46b0fd447d50a6089a'
RAW_SHA='34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63'
OLD_SHA='bf5014da5724795b91ce862de5245018568064b86daa5ad49b207ecb76b81a03'
BOUNDS={'0.25':27673,'1.0':0}; END=36895; TEST=42164
STEPS=1120; FINE=28; COARSE=112; POLICIES=('fine','coarse')

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fp(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def jobs():
    return [(r,s,a,p) for r in BOUNDS for s in range(2) for a,p in [('step_baseline',-1),('duplicate_real',-1),('vae',0),('vae',1)]]

def preflight(clean,datadir):
    from src.data import WindowConfig,make_windows,standardize
    from scripts.asoc_phase20_adequacy import references
    audit=json.loads((clean/'audit.json').read_text(encoding='utf-8'))
    path=clean/'weather_target_clean.npz'
    need(sha(path)==CLEAN_SHA and audit['output_sha256']['weather_target_clean.npz']==CLEAN_SHA,'Clean data SHA mismatch')
    for name in ('duplicates.csv','repairs.csv'):
        need(sha(clean/name)==audit['output_sha256'][name],'Repair log SHA mismatch')
    oldpath=datadir/'weather.npy'; raw=datadir/'weather'/'weather.csv'
    need(sha(oldpath)==OLD_SHA and sha(raw)==RAW_SHA,'Historical inputs changed')
    old=np.load(oldpath,allow_pickle=False)
    with np.load(path,allow_pickle=False) as z:
        x,t,f,d=(z[k] for k in ('target','timestamp_ns','repair_flag','donor_index'))
    need(x.shape==(52704,1) and x.dtype==np.float32 and np.isfinite(x).all() and not (x==-9999).any(),'Invalid clean target')
    need(t.shape==f.shape==d.shape==(len(x),) and np.all(np.diff(t)==600_000_000_000),'Invalid chronology')
    idx=np.flatnonzero(f);need(np.array_equal(np.bincount(f),[52645,50,9]) and np.all((d[idx]>=0)&(d[idx]<idx)) and not f[d[idx]].any() and np.array_equal(x[idx],x[d[idx]]),'Invalid repairs')
    need(not f[END:].any() and np.array_equal(x[33206:,0],old[33198:,0]),'Scarce/val/test target changed')
    dates=pd.to_datetime(pd.read_csv(raw,usecols=['date']).date,format='mixed',errors='raise').astype('datetime64[ns]').to_numpy().astype('int64')
    need(np.array_equal(t[33206:],dates[33198:]),'Scarce/val/test dates changed')
    need(audit['train_end']==END and audit['test_start']==TEST,'Boundary mismatch')
    cfg=WindowConfig(96,24); plans={}
    for r,start in BOUNDS.items():
        need(audit['regimes'][r]['train_start']==start and audit['regimes'][r]['train_end']==END,'Regime mismatch')
        repaired=np.flatnonzero(f[start:END])+start;need(np.all(d[repaired]>=start),'Excluded history used')
        xs,mu,sd=standardize(x,slice(start,END)); pairs={k:make_windows(xs,lo,hi,cfg) for k,lo,hi in [('train',start,END),('val',END-96,TEST),('test',TEST-96,len(x))]}
        need(len(pairs['train'][0])==audit['regimes'][r]['windows'],'Window count mismatch')
        plans[r]=dict(pairs=pairs,train_series=xs[start:END],origins=t[TEST:len(x)-23],mean=float(mu[0,0]),sd=float(sd[0,0]),refs=references(**pairs))
    return plans

def validate_curve(curve,metrics,steps=STEPS,fine=FINE,coarse=COARSE):
    c=np.asarray(curve,dtype=float)
    need(c.shape==(steps//fine,2) and np.array_equal(c[:,0],np.arange(fine,steps+1,fine)) and np.isfinite(c).all(),'Invalid curve')
    for pol in POLICIES:
        q=c if pol=='fine' else c[c[:,0]%coarse==0]; best=q[np.argmin(q[:,1])];m=metrics[pol]
        need(m['best_step']==best[0] and m['val_mse']==best[1],'Wrong validation checkpoint')
        need(all(math.isfinite(m[k]) and m[k]>=0 for k in ('test_mse','test_mae')),'Invalid test metrics')

def pool(root,r,ps,plan,cid,create):
    from scripts.asoc_real_timegan import atomic_npz,array_digest
    from scripts.asoc_phase20_adequacy import valid_pair
    path=root/'pools'/f'{r}_p{ps}.npz';meta=dict(config_id=cid,regime=r,pool_seed=ps,source=CLEAN_SHA)
    if not path.exists():
        need(create,'Referenced pool missing')
        from src.generators import gen_vae
        from src.data import WindowConfig
        from scripts.asoc_budget_controls import seed_everything
        seed_everything(ps);pair=gen_vae(plan['train_series'],WindowConfig(96,24),ratio=1.,seed=ps,epochs=30,latent=16)
        valid_pair(pair,plan['pairs']['train']);atomic_npz(path,x=pair[0],y=pair[1],metadata=json.dumps(meta,sort_keys=True),content_sha256=array_digest(pair))
    with np.load(path,allow_pickle=False) as z:
        pair=z['x'],z['y'];need(json.loads(str(z['metadata'].item()))==meta and str(z['content_sha256'].item())==array_digest(pair),'Pool metadata/content mismatch')
    valid_pair(pair,plan['pairs']['train']);return pair,path

def verify_record(root,record,key,cid,plan):
    need(tuple(record['key'])==key and record['config_id']==cid and record['optimizer_steps']==STEPS,'Run identity mismatch')
    validate_curve(record['curve'],record['metrics'])
    path=root/'origins'/('_'.join(map(str,key))+'.npz');need(sha(path)==record['origin_sha256'],'Origin SHA mismatch')
    if key[2]=='vae':
        path_pool=root/'pools'/f'{key[0]}_p{key[3]}.npz';need(sha(path_pool)==record['pool_sha256'],'Pool SHA mismatch')
    else:need(record['pool_sha256']=='','Unexpected control pool')
    with np.load(path,allow_pickle=False) as z:
        need(np.array_equal(z['origin_timestamp_ns'],plan['origins']),'Origin timestamp mismatch')
        for pol in POLICIES:
            for m in ('mse','mae'):
                q=z[f'{pol}_{m}'];need(q.shape==plan['origins'].shape and np.isfinite(q).all() and (q>=0).all(),'Invalid origin errors')
                need(math.isclose(float(q.astype('float64').mean()),record['metrics'][pol]['test_'+m],rel_tol=1e-12,abs_tol=1e-12),'Origin mean mismatch')

def report(records,root):
    from scripts.asoc_real_timegan import atomic_csv
    if not records:return
    rows=[]
    for key,rec in records.items():
        for pol in POLICIES:
            m=rec['metrics'][pol];rows.append(dict(regime=key[0],rep=key[1],arm=key[2],pool_seed=key[3],policy=pol,**m,at_budget_end=m['best_step']==STEPS,late_checkpoint=m['best_step']>=.8*STEPS,seconds=rec['seconds'],**rec['references']))
    df=pd.DataFrame(rows);atomic_csv(df,root/'runs.csv');paired=[]
    for key,rec in records.items():
        r,s,a,p=key
        if a!='vae':continue
        for ctrl in ('step_baseline','duplicate_real'):
            b=records.get((r,s,ctrl,-1))
            if b is None:continue
            for pol in POLICIES:
                a1,b1=rec['metrics'][pol],b['metrics'][pol]
                paired.append(dict(regime=r,rep=s,pool_seed=p,policy=pol,control=ctrl,**{f'delta_{m}_pct':100*(a1['test_'+m]/b1['test_'+m]-1) for m in ('mse','mae')}))
    if paired:
        q=pd.DataFrame(paired);atomic_csv(q,root/'paired.csv');cols=['delta_mse_pct','delta_mae_pct'];g=q.groupby(['regime','policy','control','pool_seed'])[cols].median().reset_index();atomic_csv(g,root/'per_pool.csv');atomic_csv(g.groupby(['regime','policy','control'])[cols].median().reset_index(),root/'summary.csv')
    write_json(root/'status.json',dict(completed=len(records),expected=len(jobs()),complete=len(records)==len(jobs()),scope='fixed compute exploratory; no cross-regime causal inference'))
    print(f'{"COMPLETE" if len(records)==len(jobs()) else "PARTIAL"}: {len(records)}/{len(jobs())} fits',flush=True)

def main():
    import torch
    from scripts.asoc_phase21_replication import fit_dual
    from scripts.asoc_budget_controls import select_device
    from scripts.asoc_real_timegan import atomic_npz
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--dry-run',action='store_true');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--gpu-index',type=int,default=0);ap.add_argument('--results-dir',type=Path,default=ROOT/'results/asoc_revision');ap.add_argument('--data-dir',type=Path,default=ROOT/'data/real');a=ap.parse_args();need(a.limit>=0,'Negative limit')
    root=a.results_dir/'phase26c_weather_forecast';clean=a.results_dir/'phase26b_weather_clean';plans=preflight(clean,a.data_dir)
    deps=['scripts/asoc_phase26c_weather_forecast.py','scripts/asoc_phase21_replication.py','scripts/asoc_phase20_adequacy.py','scripts/asoc_budget_controls.py','scripts/asoc_real_timegan.py','src/models.py','src/data.py','src/generators.py']
    protocol=dict(version=VERSION,clean_sha256=CLEAN_SHA,audit_sha256=sha(clean/'audit.json'),raw_sha256=RAW_SHA,historical_sha256=OLD_SHA,jobs=[list(k) for k in jobs()],bounds=BOUNDS,train_end=END,test_start=TEST,steps=STEPS,fine=FINE,coarse=COARSE,lookback=96,horizon=24,batch_size=64,lr=.001,vae_epochs=30,latent=16,representation='centered',source_sha256={f:sha(ROOT/f) for f in deps});cid=fp(protocol)
    pr=root/'protocol.json';records={}
    if pr.exists():need(json.loads(pr.read_text(encoding='utf-8'))==protocol,'Protocol changed; refuse overwrite')
    for path in sorted((root/'records').glob('*.json')):
        rec=json.loads(path.read_text(encoding='utf-8'));key=tuple(rec['key']);need(key in jobs() and key not in records,'Unknown/duplicate run');verify_record(root,rec,key,cid,plans[key[0]]);records[key]=rec
    pending=[k for k in jobs() if k not in records];print('CONFIG',cid,'completed',len(records),'pending',len(pending),flush=True)
    for r,p in plans.items():print(r,'train',len(p['pairs']['train'][0]),'val',len(p['pairs']['val'][0]),'test',len(p['pairs']['test'][0]),'target sd',p['sd'],flush=True)
    if a.dry_run:return
    if not pending:report(records,root);return
    dev=select_device(gpu_index=a.gpu_index);env=dict(device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,pandas=pd.__version__);ep=root/'environment.json'
    if ep.exists():need(json.loads(ep.read_text(encoding='utf-8'))==env,'Environment changed')
    else:write_json(ep,env)
    if not pr.exists():write_json(pr,protocol)
    for key in pending[:a.limit or None]:
        r,s,arm,ps=key;plan=plans[r];p=plan['pairs'];real=p['train'];ph='';train=real
        if arm!='step_baseline':
            if arm=='duplicate_real':extra=real
            else:
                extra,pp=pool(root,r,ps,plan,cid,not any(k[0]==r and k[2]=='vae' and k[3]==ps for k in records));ph=sha(pp)
            train=tuple(np.concatenate([x,y],axis=0) for x,y in zip(real,extra))
        metrics,traces,curve,samples,seconds=fit_dual(train,p['val'],p['test'],s,STEPS,COARSE,FINE,dev,mode='centered')
        op=root/'origins'/('_'.join(map(str,key))+'.npz');atomic_npz(op,origin_timestamp_ns=plan['origins'],**{f'{pol}_{m}':traces[pol][i] for pol in POLICIES for i,m in enumerate(('mse','mae'))})
        rec=dict(key=list(key),config_id=cid,optimizer_steps=STEPS,curve=curve,metrics=metrics,samples_seen=samples,seconds=seconds,origin_sha256=sha(op),pool_sha256=ph,references=plan['refs'],target_mean=plan['mean'],target_sd=plan['sd']);verify_record(root,rec,key,cid,plan);write_json(root/'records'/('_'.join(map(str,key))+'.json'),rec);records[key]=rec;print(key,'complete',flush=True)
    report(records,root)

if __name__=='__main__':main()
