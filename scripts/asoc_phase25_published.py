"""Official model-source sensitivity, R6.1/R6.3. One architecture per process."""
from __future__ import annotations
import argparse, importlib.util, json, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from scripts import asoc_phase23_temporal_uncertainty as p23
from scripts import asoc_phase24b_long_budget as p24

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM={
 'itransformer':('iTransformer','c2426e68ca13f74aaec08045c5c724d8ad328124','model/iTransformer.py','.'),
 'patchtst':('PatchTST','204c21efe0b39603ad6e2ca640ef5896646ab1a9','PatchTST_supervised/models/PatchTST.py','PatchTST_supervised'),
 'dlinear':('LTSF-Linear','0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6','models/DLinear.py','.'),
}
SEEDS=(0,1,2); POOLS=(0,1)
BUDGETS=(350,1050); GRIDS={'fine':5,'coarse':35}


def jobs():
    return [(s,a,p) for s in SEEDS for a,p in [('step_baseline',-1),('duplicate_real',-1),('vae',0),('vae',1)]]


def config(arch,L=96,H=24):
    base=dict(seq_len=L,pred_len=H,enc_in=1)
    if arch=='itransformer':
        base.update(output_attention=False,use_norm=True,d_model=256,d_ff=256,n_heads=8,e_layers=2,factor=1,dropout=.1,activation='gelu',embed='timeF',freq='h',class_strategy='projection')
    elif arch=='patchtst':
        base.update(e_layers=3,n_heads=4,d_model=16,d_ff=128,dropout=.3,fc_dropout=.3,head_dropout=0.,individual=False,patch_len=16,stride=8,padding_patch='end',revin=True,affine=False,subtract_last=False,decomposition=False,kernel_size=25)
    elif arch=='dlinear':base.update(individual=False)
    else:raise ValueError(arch)
    return base


def git(path,*args):
    return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()


def load_upstream(arch,upstream):
    folder,sha,filename,import_dir=UPSTREAM[arch];checkout=(upstream/folder).resolve()
    p23.require(checkout.is_dir(),f'Missing official checkout: {checkout}')
    p23.require(git(checkout,'rev-parse','HEAD')==sha,'Wrong upstream commit: '+folder)
    p23.require(not git(checkout,'status','--porcelain','--untracked-files=all'),'Dirty upstream checkout: '+folder)
    p23.require(not any(n in sys.modules for n in ('layers','utils','models','model')),'Upstream namespace already imported; launch fresh process')
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(checkout/import_dir))
    file=checkout/filename
    spec=importlib.util.spec_from_file_location('_asoc_official_'+arch,file)
    p23.require(spec is not None and spec.loader is not None,'Missing upstream model source')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    # Ensure generic imports resolve to the checked-out upstream rather than a local package.
    for name,m in list(sys.modules.items()):
        if name.split('.')[0] in ('layers','utils','models','model') and getattr(m,'__file__',None):
            p23.require(Path(m.__file__).resolve().is_relative_to(checkout),'Unexpected import: '+name)
    return mod.Model


class TargetWrapper(nn.Module):
    """Only shape adaptation; preserve upstream native normalization, no centering wrapper."""
    def __init__(self,arch,model,horizon):
        super().__init__();self.arch=arch;self.model=model;self.horizon=horizon
    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=1:raise ValueError('Expected target-only B,L,1')
        y=self.model(x,None,None,None) if self.arch=='itransformer' else self.model(x)
        if y.shape!=(x.shape[0],self.horizon,1):raise ValueError('Unexpected upstream output shape')
        return y[:,:,0]


def factory_for(arch,model_cls):
    def factory(_mode,L,H):
        return TargetWrapper(arch,model_cls(SimpleNamespace(**config(arch,L,H))),H)
    return factory


def smoke(factory,device):
    model=factory('native',96,24).to(device);x=torch.randn(4,96,1,device=device);y=torch.randn(4,24,device=device)
    opt=torch.optim.Adam(model.parameters(),lr=.001);model.train();loss=(model(x)-y).square().mean();loss.backward();opt.step()
    model.eval()
    with torch.no_grad(): pred=model(x)
    p23.require(tuple(pred.shape)==(4,24) and bool(torch.isfinite(pred).all()) and bool(torch.isfinite(loss)),'Smoke failed')
    print('SMOKE PASS', 'parameters',sum(p.numel() for p in model.parameters()),'device',device,flush=True)


def report(records,out,refs):
    idx={tuple(r['key']):r for r in records};rows=[];pairs=[]
    for (s,a,p),r in sorted(idx.items()):
        for b in BUDGETS:
            for q in GRIDS:
                k=f'{b}_{q}';m=r['metrics'][k];rows.append(dict(seed=s,arm=a,pool_seed=p,budget=b,policy=q,**m,**refs,seconds=r['seconds'],samples_seen=r['samples_seen']))
                if a=='vae':
                    for control in ('step_baseline','duplicate_real'):
                        if (s,control,-1) not in idx:continue
                        cm=idx[s,control,-1]['metrics'][k]
                        pairs.append(dict(seed=s,pool_seed=p,budget=b,policy=q,control=control,**{f'delta_{metric}_pct':100*(m['test_'+metric]/cm['test_'+metric]-1) for metric in ('mse','mae')}))
    if rows:p23.write_csv(out/'runs.csv',rows)
    if pairs:p23.write_csv(out/'paired.csv',pairs)
    if set(idx)!=set(jobs()):print(f'PARTIAL: {len(idx)}/12 fits; not final evidence');return
    summary=[]
    for b in BUDGETS:
        for q in GRIDS:
            for control in ('step_baseline','duplicate_real'):
                g=[r for r in pairs if (r['budget'],r['policy'],r['control'])==(b,q,control)]
                p23.require(len(g)==6,'Missing comparisons');row=dict(budget=b,policy=q,control=control,n_pairs=len(g))
                for metric in ('mse','mae'):
                    col='delta_'+metric+'_pct';row['hierarchical_median_'+col]=float(np.median([np.median([r[col] for r in g if r['pool_seed']==p]) for p in POOLS]));row[metric+'_wins']=sum(r[col]<0 for r in g)
                summary.append(row)
    p23.write_csv(out/'summary.csv',summary);print('PASS: 12/12 fits',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--arch',required=True,choices=UPSTREAM);ap.add_argument('--upstream',type=Path,default=ROOT.parent/'sli_phase25_upstream');ap.add_argument('--data-dir',type=Path,default=ROOT/'data/real');ap.add_argument('--results-dir',type=Path,default=ROOT/'results/asoc_revision');ap.add_argument('--gpu-index',type=int,default=0);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--smoke',action='store_true');ap.add_argument('--dry-run',action='store_true');ap.add_argument('--report',action='store_true');a=ap.parse_args()
    p23.require(a.limit>=0,'Negative limit')
    model_cls=load_upstream(a.arch,a.upstream);factory=factory_for(a.arch,model_cls)
    from scripts.asoc_budget_controls import seed_everything,_loader,_evaluate,select_device
    if a.smoke:
        seed_everything(0);smoke(factory,select_device(gpu_index=a.gpu_index));return
    from scripts import asoc_phase21_replication as p21,asoc_phase20_adequacy as p20
    from scripts.asoc_real_timegan import atomic_npz
    import pandas as pd
    from importlib.metadata import version, PackageNotFoundError
    def package(name):
        try:return version(name)
        except PackageNotFoundError:return None
    results=a.results_dir.resolve();source=results/'phase21_replication';out=results/'phase25_published'/a.arch
    origin,_,fps,pool_hash=p23.load_records(source)
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf-8'))
    for file,sha in protocol['source_sha256'].items():p23.require(p23.sha(ROOT/file)==sha,'Phase 21 source changed: '+file)
    ref=results/'real_budget_controls.csv';p23.require(p23.sha(ref)==protocol['reference_sha256'],'Reference file changed')
    plan=p20.preflight(a.data_dir.resolve(),pd.read_csv(ref))['electricity'];p=plan['pairs'];real=p['train']
    p23.require(plan['raw_sha']==protocol['raw_sha256']['electricity'] and plan['meta']['matched_steps']==350 and np.array_equal(origin,np.arange(plan['test_start'],plan['test_start']+plan['meta']['test_windows'])),'ETTh1 plan mismatch')
    pools={}
    for ps in POOLS:
        pair,path,sha=p21.new_pool(source,'electricity',ps,plan,p23.CONFIG_ID,None,create=False);p23.require(sha==pool_hash[ps],'Historical pool changed');pools[ps]=pair
    dev=select_device(gpu_index=a.gpu_index)
    env=dict(device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,python=sys.version,dependencies={k:package(k) for k in ('pandas','einops','reformer-pytorch')})
    oldenv=json.loads((source/'environment.json').read_text(encoding='utf-8'))
    p23.require(all(env.get(k)==v for k,v in oldenv.items()),'Core Phase 21 environment changed')
    meta=dict(version='25_published_v1',reviewers=['ROUND2-R6.1','ROUND2-R6.3'],architecture=a.arch,upstream_sha=UPSTREAM[a.arch][1],model_config=config(a.arch),jobs=[list(k) for k in jobs()],budgets=list(BUDGETS),grids=GRIDS,lr=.001,batch_size=64,environment=env,source_sha256={f:p23.sha(ROOT/f) for f in ['scripts/asoc_phase25_published.py','scripts/asoc_phase24b_long_budget.py','scripts/asoc_phase23_temporal_uncertainty.py']},phase21_protocol_sha256=p23.sha(source/'protocol.json'),input_records=fps,pools={str(k):pool_hash[k] for k in POOLS},scope='native official model code; adapted target-only 96-to-24, not reproduction of upstream benchmark')
    cid=p20.fp(meta);records=[];done=set();mp=out/'protocol.json'
    if out.exists():
        p23.require(mp.exists() and json.loads(mp.read_text(encoding='utf-8'))==meta,'Protocol mismatch; do not overwrite')
        for path in sorted((out/'records').glob('*.json')):
            r=json.loads(path.read_text(encoding='utf-8'));key=tuple(r['key']);name=p21.job_id(key)
            p23.require(key in jobs() and key not in done and r['config_id']==cid and path.name==name+'.json','Invalid record')
            p24.verify_result(r,out/'origins'/f'{name}.npz',origin);records.append(r);done.add(key)
    pending=[k for k in jobs() if k not in done];print('CONFIG',cid,'completed',len(done),'pending',len(pending),flush=True)
    if a.dry_run:return
    if a.report or not pending:
        p23.require(bool(records),'No completed records');report(records,out,plan['refs']);return
    if not out.exists():out.mkdir(parents=True);p21.write_json(mp,meta)
    for key in pending[:a.limit or None]:
        s,arm,ps=key;name=p21.job_id(key)
        train=real if arm=='step_baseline' else tuple(np.concatenate([x,y],axis=0) for x,y in zip(real,real if arm=='duplicate_real' else pools[ps]))
        metrics,traces,curve,samples,seconds=p24.fit_nested(train,p['val'],p['test'],s,dev,factory=factory,seed_everything=seed_everything,loader=_loader,evaluate=_evaluate,isolated_rng=p21.isolated_rng,budgets=BUDGETS,grids=GRIDS)
        op=out/'origins'/f'{name}.npz';atomic_npz(op,origin=origin,**traces)
        r=dict(key=list(key),config_id=cid,curve=curve,metrics=metrics,samples_seen=samples,seconds=seconds,origin_sha256=p23.sha(op));p24.verify_result(r,op,origin);p21.write_json(out/'records'/f'{name}.json',r);records.append(r);print(key,'complete',flush=True)
    report(records,out,plan['refs'])

if __name__=='__main__':main()
