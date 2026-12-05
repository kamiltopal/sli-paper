"""Round 2 R2.3: fixed longer-budget sensitivity on centered ETTh1.
New output only. Reuse exact Phase 21 pools and nested validation checkpoints.
"""
from __future__ import annotations
import argparse, copy, json, math, time
from pathlib import Path
import numpy as np
import torch
from scripts import asoc_phase23_temporal_uncertainty as p23

ROOT=Path(__file__).resolve().parents[1]
BUDGETS=(350,1050)
GRIDS={'fine':5,'coarse':35}
SEEDS=tuple(range(5))
POOLS=(0,1)
VERSION='24b_long_budget_v1'


def jobs():
    return [(s,a,p) for s in SEEDS for a,p in [('step_baseline',-1),('duplicate_real',-1)]+[('vae',p) for p in POOLS]]


def fit_nested(train,val,test,rep,device,*,factory,seed_everything,loader,evaluate,isolated_rng,budgets=BUDGETS,grids=GRIDS,batch_size=64,lr=.001):
    """One trajectory; retain best state for each budget/grid, test only afterwards."""
    fine=min(grids.values()); end=max(budgets)
    p23.require(all(b%g==0 for b in budgets for g in grids.values()) and all(g%fine==0 for g in grids.values()),'Non-nested grids')
    seed_everything(rep)
    model=factory('centered',train[0].shape[1],train[1].shape[1]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    batches=loader(train,batch_size,True); it=iter(batches)
    best={(b,q):(float('inf'),0,None) for b in budgets for q in grids}
    curve=[]; samples=0
    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)
    sync(); tick=time.perf_counter()
    for s in range(1,end+1):
        try: x,y=next(it)
        except StopIteration: it=iter(batches); x,y=next(it)
        model.train(); x,y=x.to(device),y.to(device); samples+=len(x)
        opt.zero_grad(set_to_none=True); loss=torch.nn.functional.mse_loss(model(x),y)
        p23.require(bool(torch.isfinite(loss)),'Nonfinite training loss'); loss.backward(); opt.step()
        if s%fine==0:
            with isolated_rng(): v,_=evaluate(model,val,batch_size,device)
            p23.require(math.isfinite(v) and v>=0,'Invalid validation loss'); curve.append([s,float(v)])
            for (b,q),old in best.items():
                if s<=b and s%grids[q]==0 and v<old[0]:
                    best[b,q]=(float(v),s,copy.deepcopy(model.state_dict()))
    metrics={}; traces={}
    for (b,q),(v,s,state) in best.items():
        p23.require(state is not None,'Missing checkpoint'); model.load_state_dict(state); model.eval()
        ms=[];ma=[]
        with isolated_rng(),torch.no_grad():
            for x,y in loader(test,batch_size,False):
                e=model(x.to(device))-y.to(device)
                ms.append(e.square().mean(1).cpu().numpy()); ma.append(e.abs().mean(1).cpu().numpy())
        key=f'{b}_{q}';m=np.concatenate(ms);a=np.concatenate(ma)
        p23.require(np.isfinite(m).all() and np.isfinite(a).all(),'Nonfinite test loss')
        metrics[key]=dict(best_step=s,val_mse=v,test_mse=float(m.astype('float64').mean()),test_mae=float(a.astype('float64').mean()))
        traces[key+'_mse']=m;traces[key+'_mae']=a
    sync();return metrics,traces,curve,samples,time.perf_counter()-tick


def verify_result(record,origin_path,origin):
    c=np.asarray(record['curve'],dtype=float)
    p23.require(c.shape==(210,2) and np.array_equal(c[:,0],np.arange(5,1051,5)) and np.isfinite(c).all() and (c[:,1]>=0).all(),'Invalid long trajectory')
    p23.require(p23.sha(origin_path)==record['origin_sha256'],'New origin hash mismatch')
    with np.load(origin_path,allow_pickle=False) as z:
        p23.require(np.array_equal(z['origin'],origin),'Origin mismatch')
        for b in BUDGETS:
            for q,g in GRIDS.items():
                k=f'{b}_{q}'; sub=c[(c[:,0]<=b)&(c[:,0]%g==0)]; best=sub[np.argmin(sub[:,1])]; m=record['metrics'][k]
                p23.require(m['best_step']==best[0] and np.isclose(m['val_mse'],best[1],rtol=1e-12,atol=1e-14),'Checkpoint mismatch')
                for metric in ('mse','mae'):
                    a=z[k+'_'+metric];p23.require(a.shape==origin.shape and np.isfinite(a).all() and (a>=0).all() and np.isclose(a.astype('float64').mean(),m['test_'+metric],rtol=1e-10,atol=1e-12),'New loss mismatch')


def report(records,out,refs):
    rows=[]; pairs=[]; index={tuple(r['key']):r for r in records}
    for (s,a,p),r in sorted(index.items()):
        for b in BUDGETS:
            for q in GRIDS:
                k=f'{b}_{q}';m=r['metrics'][k]
                rows.append(dict(seed=s,arm=a,pool_seed=p,budget=b,policy=q,**m,**refs,prefix_max_abs=r['prefix_max_abs'],prefix_close=r['prefix_close']))
                if a=='vae':
                    for control in ('step_baseline','duplicate_real'):
                        if (s,control,-1) not in index:continue
                        cm=index[s,control,-1]['metrics'][k]
                        pairs.append(dict(seed=s,pool_seed=p,budget=b,policy=q,control=control,delta_mse=m['test_mse']-cm['test_mse'],delta_mae=m['test_mae']-cm['test_mae'],delta_mse_pct=100*(m['test_mse']/cm['test_mse']-1),delta_mae_pct=100*(m['test_mae']/cm['test_mae']-1)))
    if rows:p23.write_csv(out/'runs.csv',rows)
    if pairs:p23.write_csv(out/'paired.csv',pairs)
    if len(records)==len(jobs()):
        summary=[]
        for b in BUDGETS:
            for q in GRIDS:
                for control in ('step_baseline','duplicate_real'):
                    g=[r for r in pairs if (r['budget'],r['policy'],r['control'])==(b,q,control)]
                    p23.require(len(g)==10,'Missing paired comparison')
                    row=dict(budget=b,policy=q,control=control,n_pairs=len(g))
                    for metric in ('mse','mae'):
                        col='delta_'+metric+'_pct';row['hierarchical_median_'+col]=float(np.median([np.median([r[col] for r in g if r['pool_seed']==p]) for p in POOLS]));row[metric+'_wins']=sum(r[col]<0 for r in g)
                    summary.append(row)
        p23.write_csv(out/'summary.csv',summary)
        print('PASS: 20/20 fits; 350 and 1050 step comparisons complete',flush=True)
    else: print(f'PARTIAL: {len(records)}/20 fits; not final evidence',flush=True)


def main():
    from scripts import asoc_phase21_replication as p21, asoc_phase20_adequacy as p20
    from scripts.asoc_budget_controls import seed_everything,_loader,_evaluate,select_device
    from scripts.asoc_real_timegan import atomic_npz
    import pandas as pd
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=ROOT/'data/real');ap.add_argument('--results-dir',type=Path,default=ROOT/'results/asoc_revision')
    ap.add_argument('--gpu-index',type=int,default=0);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--dry-run',action='store_true');ap.add_argument('--report',action='store_true');a=ap.parse_args()
    p23.require(a.limit>=0,'Negative limit')
    results=a.results_dir.resolve();source=results/'phase21_replication';out=results/'phase24b_long_budget'
    origin,_,fps,pool_hash=p23.load_records(source)
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf-8'))
    for file,sha in protocol['source_sha256'].items():p23.require(p23.sha(ROOT/file)==sha,'Phase 21 source changed: '+file)
    ref=results/'real_budget_controls.csv';p23.require(p23.sha(ref)==protocol['reference_sha256'],'Reference file changed')
    plans=p20.preflight(a.data_dir.resolve(),pd.read_csv(ref));plan=plans['electricity'];p=plan['pairs'];real=p['train']
    p23.require(plan['raw_sha']==protocol['raw_sha256']['electricity'] and plan['meta']['matched_steps']==350 and np.array_equal(origin,np.arange(plan['test_start'],plan['test_start']+plan['meta']['test_windows'])),'ETTh1 plan mismatch')
    pools={}
    for ps in POOLS:
        pair,path,sha=p21.new_pool(source,'electricity',ps,plan,p23.CONFIG_ID,None,create=False)
        p23.require(sha==pool_hash[ps],'Historical pool changed');pools[ps]=pair
    env=json.loads((source/'environment.json').read_text(encoding='utf-8'))
    meta=dict(version=VERSION,reviewers=['ROUND2-R2.3','ROUND2-R6.4'],jobs=[list(k) for k in jobs()],budgets=list(BUDGETS),grids=GRIDS,phase21_config=p23.CONFIG_ID,phase21_protocol_sha256=p23.sha(source/'protocol.json'),source_sha256={f:p23.sha(ROOT/f) for f in ['scripts/asoc_phase24b_long_budget.py','scripts/asoc_phase23_temporal_uncertainty.py']},input_records=fps,pools={str(p):pool_hash[p] for p in POOLS},environment=env,scope='post-review fixed subset sensitivity; no independent test period or new VAE pools')
    cid=p20.fp(meta); records=[];done=set(); mp=out/'protocol.json'
    if out.exists():
        p23.require(mp.exists() and json.loads(mp.read_text(encoding='utf-8'))==meta,'Long-budget protocol mismatch; do not overwrite')
        for path in sorted((out/'records').glob('*.json')):
            r=json.loads(path.read_text(encoding='utf-8'));k=tuple(r['key']); name=p21.job_id(k)
            p23.require(k in jobs() and k not in done and r['config_id']==cid and path.name==name+'.json','Invalid completed job')
            old_fp=next(f for f in fps if f['record']==f'replication_electricity_centered_{name}.json')
            p23.require(r['original_record_sha256']==old_fp['record_sha256'],'Original record fingerprint mismatch')
            old=json.loads((source/'records'/old_fp['record']).read_text(encoding='utf-8'))
            prefix=np.asarray(r['curve'])[:70,1];archived=np.asarray(old['curve'])[:,1]
            p23.require(r['prefix_max_abs']==float(np.max(np.abs(prefix-archived))) and r['prefix_close']==bool(np.allclose(prefix,archived,rtol=1e-5,atol=1e-7)),'Prefix diagnostic mismatch')
            verify_result(r,out/'origins'/f'{name}.npz',origin);records.append(r);done.add(k)
    pending=[k for k in jobs() if k not in done];print(f'CONFIG {cid} completed {len(done)} pending {len(pending)}',flush=True)
    if a.dry_run:return
    if a.report or not pending:
        p23.require(bool(records),'No records to report');report(records,out,plan['refs']);return
    dev=select_device(gpu_index=a.gpu_index)
    p23.require(dev.type=='cuda','Original CUDA device required')
    current=dict(device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__)
    p23.require(current==env,'GPU/software environment differs from Phase 21')
    if not out.exists():out.mkdir(parents=True);p21.write_json(mp,meta)
    for s,arm,ps in pending[:a.limit or None]:
        key=(s,arm,ps);name=p21.job_id(key);old_path=source/'records'/f'replication_electricity_centered_{name}.json'
        old=json.loads(old_path.read_text(encoding='utf-8'));old_fp=next(f for f in fps if f['record']==old_path.name)
        p23.require(p23.sha(old_path)==old_fp['record_sha256'],'Original record changed')
        train=real if arm=='step_baseline' else tuple(np.concatenate([x,y],axis=0) for x,y in zip(real,real if arm=='duplicate_real' else pools[ps]))
        metrics,traces,curve,samples,seconds=fit_nested(train,p['val'],p['test'],s,dev,factory=p21.factory,seed_everything=seed_everything,loader=_loader,evaluate=_evaluate,isolated_rng=p21.isolated_rng)
        prefix=np.asarray(curve)[:70,1];archived=np.asarray(old['curve'])[:,1]
        op=out/'origins'/f'{name}.npz';atomic_npz(op,origin=origin,**traces)
        r=dict(key=list(key),config_id=cid,curve=curve,metrics=metrics,samples_seen=samples,seconds=seconds,origin_sha256=p23.sha(op),original_record_sha256=old_fp['record_sha256'],prefix_max_abs=float(np.max(np.abs(prefix-archived))),prefix_close=bool(np.allclose(prefix,archived,rtol=1e-5,atol=1e-7)))
        verify_result(r,op,origin);p21.write_json(out/'records'/f'{name}.json',r);records.append(r)
        print(key,'prefix_close',r['prefix_close'],'prefix_max_abs',r['prefix_max_abs'],flush=True)
    report(records,out,plan['refs'])


if __name__=='__main__':main()
