"""Round 2 descriptive sensitivity audit; no training or threshold fitting."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np
import pandas as pd

VERSION = 'phase26_descriptive_audit_v1'
CONFIG_ID = '8e16613654a78ad3fbdf7a00facd40037b4d2c8d0b7ac8ed46e6a0aeeac34d54'
HASHES = {'weather':'bf5014da5724795b91ce862de5245018568064b86daa5ad49b207ecb76b81a03',
          'electricity':'c5fcd66ef85a284a7227fb4373a76e9c6d7469eed5f8ed6412598c8d981927ab'}
EXPECTED = {'weather':(33198,36887,42156,10517,3570,1120), 'electricity':(10974,12194,13935,3462,1101,350)}
DISTANCES = ('marginal_w1','sliced_w1','spectral_js','acf_mae')
CONTROLS = ('duplicate_real','step_baseline')
POLICIES = ('coarse','fine')
INPUTS = ('omega_series.csv','omega_stratified.csv','historical_h4_confusion_metrics.csv',
          'h4_real_domain_sensitivity.csv','h4_archived.csv','h4_matched.csv','fidelity_joined.csv')


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def historical_inputs(path):
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None,'Input ZIP CRC failed')
        need(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(INPUTS)|{'manifest.json'},'Unexpected input bundle members')
        meta=json.loads(z.read('manifest.json'))
        need(set(meta)==set(INPUTS),'Unexpected manifest')
        frames={}
        for n in INPUTS:
            b=z.read(n)
            need(sha_bytes(b)==meta[n]['sha256'],f'{n}: input hash mismatch')
            frames[n]=pd.read_csv(io.BytesIO(b))
    return frames,meta


def omega_audit(df, reference):
    d=df.copy();d['seed']=d.file.str.extract(r'^om[0-9.]+_plain_s(\d+)\.npy$')[0].astype(int)
    keys=['arch','regime','omega','seed']
    need(len(d)==32 and not d.duplicated(keys).any(),'Unexpected omega series design')
    need(set(d.arch)=={'patchtst','itransformer'} and set(d.regime)=={.1,1.} and set(d.omega)=={.2,.5,.8},'Wrong omega levels')
    need(np.isfinite(d[['dup','step']].to_numpy()).all(),'Invalid omega contrasts')
    rows=[];pairs=[]
    for (arch,regime),g in d.groupby(['arch','regime']):
        sets=[set(g[g.omega==om].seed) for om in (.2,.5,.8)]
        need(sets==[{0,1},{0,1,2,3},{0,1}],'Unexpected omega seed sets')
        common=set.intersection(*sets)
        for om,part in g.groupby('omega'):
            ref=reference[(reference.arch==arch)&(reference.regime==regime)&(reference.omega==om)]
            need(len(ref)==1 and int(ref.n_series.iloc[0])==len(part),'Omega reference missing')
            need(np.allclose(part[['dup','step']].median().to_numpy(),ref[['dup_pct','step_pct']].iloc[0].to_numpy(dtype=float),atol=1e-10,rtol=0),'Omega reference mismatch')
            for name,sub in [('all_selected',part),('common_seeds_0_1',part[part.seed.isin(common)])]:
                rows.append(dict(arch=arch,regime=regime,omega=om,scope=name,n_series=len(sub),dup_pct=sub.dup.median(),step_pct=sub.step.median()))
        for seed in sorted(common):
            p=g[g.seed==seed].set_index('omega')
            for col in ('dup','step'):
                pairs.append(dict(arch=arch,regime=regime,seed=seed,control=col,delta_02=p.loc[.2,col],delta_05=p.loc[.5,col],delta_08=p.loc[.8,col],high_minus_low_pp=p.loc[.8,col]-p.loc[.2,col],middle_minus_low_pp=p.loc[.5,col]-p.loc[.2,col]))
    return pd.DataFrame(rows),pd.DataFrame(pairs)


def h4_audit(df,scope,expected_n):
    rows=[];key=['file','series_seed','regime','arch','generator'];policies={'h4_validation','never','always','if_scarce','oracle_test_only'}
    need(set(df.policy)==policies,'Missing H4 policy')
    ref=None
    for pol,g in df.groupby('policy'):
        need(len(g)==expected_n and not g.duplicated(key).any(),'Unexpected H4 cell count or duplicate')
        g=g.sort_values(key).reset_index(drop=True)
        need(np.isfinite(g[['base_test_mse','aug_test_mse','delta_pct','realized_delta_pct']].to_numpy()).all() and (g.base_test_mse>0).all(),'Invalid H4 losses')
        if ref is None:ref=g[key+['delta_pct']]
        else:need(ref.equals(g[key+['delta_pct']]),'H4 policies evaluated on different cells')
        need(np.allclose(100*(g.aug_test_mse/g.base_test_mse-1),g.delta_pct,rtol=0,atol=1e-8),'H4 effect mismatch')
        need(g.selected_augment.isin([True,False]).all(),'Nonboolean H4 selection')
        pred=g.selected_augment.astype(bool);actual=g.delta_pct<0
        need(np.allclose(np.where(pred,g.delta_pct,0.),g.realized_delta_pct,rtol=0,atol=1e-8),'H4 realized loss mismatch')
        tp=int((pred&actual).sum());tn=int((~pred&~actual).sum());fp=int((pred&~actual).sum());fn=int((~pred&actual).sum())
        pos=tp/(tp+fn) if tp+fn else np.nan;neg=tn/(tn+fp) if tn+fp else np.nan
        den=(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
        rows.append(dict(scope=scope,policy=pol,n_cells=len(g),tp=tp,tn=tn,fp=fp,fn=fn,positive_recall=pos,negative_recall=neg,balanced_accuracy=(pos+neg)/2,mcc=(tp*tn-fp*fn)/np.sqrt(den) if den else np.nan,mean_realized_delta_pct=g.realized_delta_pct.mean()))
    return pd.DataFrame(rows)


def rank_corr(x,y):
    # Spearman correlation with average ranks; no inference on dependent cells.
    a=pd.Series(x).rank().to_numpy();b=pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else np.nan


def historical_fidelity(df):
    need(len(df)==12 and not df.duplicated(['family','series_id','regime']).any(),'Unexpected Phase 13 series/regimes')
    need(set(df.regime)=={.1,1.} and set(df.original_vae_pool_persisted)=={False},'Wrong Phase 13 provenance')
    rows=[]
    for scope,g in [('all_paired_regimes',df),('regime_0.10',df[df.regime==.1]),('regime_1.00',df[df.regime==1.])]:
        need(len(g)==(12 if scope.startswith('all') else 6),'Missing fidelity rows')
        for m in DISTANCES:
            for c in CONTROLS:
                x=g['vae_'+m];y=g['vae_vs_'+c+'_mse_pct']
                need(np.isfinite(x).all() and np.isfinite(y).all(),'Invalid fidelity data')
                rows.append(dict(scope=scope,n_rows=len(g),n_distinct_series=len(g[['family','series_id']].drop_duplicates()),distance=m,control=c,spearman_rho=rank_corr(x,y),provenance='reconstructed_not_original',interpretation='descriptive_only'))
    return pd.DataFrame(rows)


def load_phase21(root):
    records={};pool_hashes={};origin_count=0
    for p in sorted((root/'records').glob('*.json')):
        r=json.loads(p.read_text(encoding='utf-8'));k=tuple(r['key'])
        if k[0]!='replication':continue
        _,d,mode,rep,arm,ps=k
        need(k not in records and d in HASHES and mode=='centered' and rep in range(20),'Unexpected Phase 21 key')
        need(r['config_id']==CONFIG_ID and r['data_sha256']==HASHES[d] and r['optimizer_steps']==EXPECTED[d][5],'Phase 21 config/data mismatch')
        need((arm in CONTROLS and ps==-1) or (arm=='vae' and ps in range(5)),'Unexpected Phase 21 arm')
        name='_'.join(map(str,k));op=root/'origins'/f'{name}.npz'
        need(r['origin_file']==f'origins/{name}.npz' and sha_file(op)==r['origin_sha256'],'Origin hash mismatch')
        with np.load(op,allow_pickle=False) as z:
            start=EXPECTED[d][2];n=EXPECTED[d][3]
            need(np.array_equal(z['origin'],np.arange(start,start+n)),'Origin grid mismatch')
            for policy in POLICIES:
                for metric in ('mse','mae'):
                    a=z[f'{policy}_{metric}'];v=r['metrics'][policy]['test_'+metric]
                    need(a.shape==(n,) and np.isfinite(a).all() and (a>=0).all() and np.isclose(a.mean(dtype=np.float64),v,rtol=0,atol=1e-12),'Origin mean mismatch')
        origin_count+=1
        if arm=='vae':
            rel=f'phase21_replication/pools/{d}_vae_p{ps}.npz';pool=root/'pools'/f'{d}_vae_p{ps}.npz'
            need(r['pool_file']==rel,'Pool path mismatch')
            if (d,ps) not in pool_hashes:pool_hashes[d,ps]=sha_file(pool)
            need(pool_hashes[d,ps]==r['pool_sha256'],'Pool hash mismatch')
        records[k]=r
    expected={('replication',d,'centered',r,a,p) for d in HASHES for r in range(20) for a,p in [('step_baseline',-1),('duplicate_real',-1)]+[('vae',i) for i in range(5)]}
    need(set(records)==expected and len(pool_hashes)==10,'Incomplete Phase 21 replication')
    return records,pool_hashes,origin_count


def exact_pool_audit(root,data_dir):
    from src.data import prepare,WindowConfig
    from scripts.asoc_fidelity import diagnostic_metrics
    records,hashes,count=load_phase21(root);rows=[];effects=[]
    for d in HASHES:
        path=data_dir/f'{d}.npy';need(sha_file(path)==HASHES[d],'Prepared source hash mismatch')
        a=np.load(path,allow_pickle=False);start,end,_,_,n,_=EXPECTED[d]
        need(a.dtype==np.float32 and a.ndim==2 and a.shape[1]==3 and np.isfinite(a).all() and not (a[start:,0]==-9999).any(),'Invalid active target')
        p=prepare(a,.1,WindowConfig(96,24));need(p['train_start']==start and int(len(a)*.7)==end and len(p['train'][0])==n,'Training boundary mismatch')
        x,y=p['train'];real=(x[:,:,:1],y)
        for ps in range(5):
            with np.load(root/'pools'/f'{d}_vae_p{ps}.npz',allow_pickle=False) as z:pool=(z['x'],z['y'])
            need(pool[0].shape==real[0].shape and pool[1].shape==real[1].shape,'Pool shape mismatch')
            row=dict(domain=d,pool_seed=ps,pool_sha256=hashes[d,ps],data_sha256=HASHES[d],train_start=start,train_end=end,provenance='exact_persisted_phase21_pool')
            row.update(diagnostic_metrics(real,pool,sample_windows=512,projections=32,seed=13071));rows.append(row)
            for policy in POLICIES:
                for control in CONTROLS:
                    ds=[]
                    for rep in range(20):
                        v=records['replication',d,'centered',rep,'vae',ps]['metrics'][policy]['test_mse']
                        b=records['replication',d,'centered',rep,control,-1]['metrics'][policy]['test_mse'];need(b>0,'Nonpositive control MSE');ds.append(100*(v/b-1))
                    effects.append(dict(domain=d,pool_seed=ps,policy=policy,control=control,n_model_seeds=20,median_paired_delta_pct=np.median(ds),wins=sum(v<0 for v in ds)))
    pool_df=pd.DataFrame(rows);effect_df=pd.DataFrame(effects);merged=effect_df.merge(pool_df,on=['domain','pool_seed'],validate='many_to_one');corr=[]
    for (domain,policy,control),g in merged.groupby(['domain','policy','control']):
        need(len(g)==5,'Wrong pool-level analysis unit')
        for m in DISTANCES:
            corr.append(dict(domain=domain,policy=policy,control=control,n_pools=5,distance=m,spearman_rho=rank_corr(g['vae_'+m],g.median_paired_delta_pct),interpretation='exploratory_same_domain_same_test_period'))
    return pool_df,effect_df,pd.DataFrame(corr),count


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--inputs',type=Path,default=Path('ASOC_Phase26_Historical_Inputs.zip'));ap.add_argument('--results-dir',type=Path,default=Path('results/asoc_revision'));ap.add_argument('--data-dir',type=Path,default=Path('data/real'));ap.add_argument('--historical-only',action='store_true');ap.add_argument('--output',type=Path);a=ap.parse_args(argv)
    out=a.output or a.results_dir/('phase26_historical_only' if a.historical_only else 'phase26_descriptors');need(not out.exists(),'Output already exists; use --output for a separate audit')
    f,manifest=historical_inputs(a.inputs);o,p=omega_audit(f['omega_series.csv'],f['omega_stratified.csv']);h=h4_audit(f['h4_archived.csv'],'historical_fixed_epoch',1458);m=h4_audit(f['h4_matched.csv'],'matched_dlinear',27)
    ref=f['historical_h4_confusion_metrics.csv'].set_index('policy');check=h.set_index('policy').loc[ref.index,ref.columns];need(np.allclose(check.to_numpy(dtype=float),ref.to_numpy(dtype=float),rtol=0,atol=1e-10,equal_nan=True),'Historical H4 reference mismatch')
    tables={'omega_balanced.csv':o,'omega_common_seed_contrasts.csv':p,'h4_recomputed.csv':pd.concat([h,m],ignore_index=True),'h4_real_domain_archived_summary.csv':f['h4_real_domain_sensitivity.csv'],'fidelity_reconstructed_correlations.csv':historical_fidelity(f['fidelity_joined.csv'])}
    audit=dict(version=VERSION,source_bundle_sha256=sha_file(a.inputs),source_manifest=manifest,historical_only=a.historical_only,analysis='descriptive retrospective; no fitted selector, no p-values, no new forecasting or generator training',source_script_sha256=sha_file(Path(__file__)),numpy=np.__version__,pandas=pd.__version__,historical_real_domain_h4='copied archived summary, not independently recalculated')
    if not a.historical_only:
        pools,effects,corr,count=exact_pool_audit(a.results_dir/'phase21_replication',a.data_dir)
        tables.update({'exact_pool_fidelity.csv':pools,'exact_pool_effects.csv':effects,'exact_pool_correlations.csv':corr});audit.update(phase21_config_id=CONFIG_ID,verified_origin_records=count,verified_pools=len(pools),prepared_sha256=HASHES)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        t=Path(tmp)/'output';t.mkdir()
        for name,df in tables.items():df.to_csv(t/name,index=False)
        audit['output_sha256']={name:sha_file(t/name) for name in tables};(t/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True),encoding='utf-8');t.rename(out)
    print('PASS: historical omega/H4/fidelity audit' + ('; 280 origin records, 10 exact pools' if not a.historical_only else '; exact pools not evaluated'))
    print(out)

if __name__=='__main__':main()
