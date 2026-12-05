"""Round 2 R2.3: read-only validation-trajectory audit of centered ETTh1.
No training or checkpoint selection changes. Requires Phase 23 archive verifier.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scripts import asoc_phase23_temporal_uncertainty as p23

ROOT=Path(__file__).resolve().parents[1]
STEPS=np.arange(5,351,5)
ARMS=('step_baseline','duplicate_real','vae')
LATE=280


def inspect_curve(record):
    c=np.asarray(record['curve'],dtype=np.float64)
    p23.require(c.shape==(70,2) and np.array_equal(c[:,0],STEPS), 'Invalid validation grid')
    p23.require(np.isfinite(c).all() and (c[:,1]>=0).all(), 'Invalid validation loss')
    v=c[:,1];out={}
    for policy,stride in [('fine',1),('coarse',7)]:
        ix=np.arange(stride-1,len(v),stride); k=ix[np.argmin(v[ix])]
        step=int(STEPS[k]);best=float(v[k]); m=record['metrics'][policy]
        p23.require(step==m['best_step'] and np.isclose(best,m['val_mse'],rtol=1e-12,atol=1e-14), 'Checkpoint mismatch')
        out[policy]=dict(best_step=step,best_val_mse=best,first_checkpoint=step==5*stride,
                         final_checkpoint=step==350,late_checkpoint=step>=LATE,
                         final_val_mse=float(v[-1]),final_minus_best=float(v[-1]-best))
    p23.require(out['fine']['best_val_mse']<=out['coarse']['best_val_mse'], 'Invalid nested checkpoints')
    return v,out


def summarize(arm,policy,rows):
    a=[r for r in rows if r['arm']==arm and r['policy']==policy]
    s=np.array([r['best_step'] for r in a]); gaps=np.array([r['final_minus_best'] for r in a])
    return dict(arm=arm,policy=policy,n_fits=len(a),min_step=int(s.min()),q25_step=float(np.quantile(s,.25)),
                median_step=float(np.median(s)),q75_step=float(np.quantile(s,.75)),max_step=int(s.max()),
                first_count=sum(r['first_checkpoint'] for r in a),final_count=sum(r['final_checkpoint'] for r in a),
                late_ge_280_count=sum(r['late_checkpoint'] for r in a),median_final_minus_best=float(np.median(gaps)))


def run(root,out):
    p23.require(not out.exists(),'Output already exists; choose a new output directory')
    p23.require(root.resolve() not in out.resolve().parents and out.resolve()!=root.resolve(),'Output must be outside source archive')
    _,_,fingerprints,pools=p23.load_records(root)
    rows=[]; curves={a:[] for a in ARMS}; selected=[]; long=[]
    for s,a,p in sorted(p23.expected_keys()):
        name=f'replication_electricity_centered_{s}_{a}_{p}.json'; path=root/'records'/name
        fp=next(f for f in fingerprints if f['record']==name)
        record=json.loads(path.read_text(encoding='utf-8-sig'))
        p23.require(p23.sha(path)==fp['record_sha256'],'Record changed during audit')
        v,checkpoints=inspect_curve(record);curves[a].append(v)
        for policy,vals in checkpoints.items():
            rows.append(dict(seed=s,arm=a,pool_seed=p,policy=policy,**vals))
        for step,loss in zip(STEPS,v):
            long.append(dict(seed=s,arm=a,pool_seed=p,step=int(step),val_mse=float(loss)))
            # Fixed representative runs: seed 0, pool 0 (controls have no pool).
            if s==0 and p in (-1,0):
                selected.append(dict(arm=a,seed=s,pool_seed=p,step=int(step),val_mse=float(loss)))
    summary=[summarize(a,q,rows) for a in ARMS for q in ('fine','coarse')]
    trajectory=[]; windows=[]
    for a in ARMS:
        v=np.stack(curves[a]); q=np.quantile(v,[.25,.5,.75],axis=0)
        for i,step in enumerate(STEPS):
            trajectory.append(dict(arm=a,step=int(step),n_fits=len(v),q25_val_mse=float(q[0,i]),median_val_mse=float(q[1,i]),q75_val_mse=float(q[2,i])))
        # Within-fit late change, not a significance test or a convergence proof.
        # Fixed descriptive windows 215..280 and 285..350, each 14 evaluations.
        change=np.median(v[:,56:],axis=1)-np.median(v[:,42:56],axis=1)
        windows.append(dict(arm=a,n_fits=len(v),median_late_minus_previous=float(np.median(change)),
                            n_late_window_lower=int((change<0).sum()),n_late_window_equal=int((change==0).sum())))
    out.mkdir(parents=True)
    for filename,data in [('checkpoints.csv',rows),('checkpoint_summary.csv',summary),('validation_trajectories.csv',long),
                          ('trajectory_quantiles.csv',trajectory),('representative_seed0.csv',selected),
                          ('late_window_diagnostics.csv',windows),('source_index.csv',fingerprints)]:
        p23.write_csv(out/filename,data)
    meta=dict(phase='24a_optimization_adequacy_v1',reviewers=['ROUND2-R2.3','ROUND2-R6.4'],config_id=p23.CONFIG_ID,
              protocol_sha256=p23.sha(root/'protocol.json'),pool_sha256=pools,n_fits=len(fingerprints),budget=350,
              fine_grid=5,coarse_grid=35,late_threshold_inclusive=LATE,
              representative='fixed seed 0, VAE pool 0',late_windows=[[215,280],[285,350]],
              scope='descriptive validation-only audit of completed Phase 21 trajectories; not proof of convergence or longer-budget robustness',
              design_status='post-review analysis of existing experiments; not prospective preregistration',
              numpy=np.__version__,script_sha256=p23.sha(Path(__file__)),verifier_sha256=p23.sha(Path(p23.__file__)))
    (out/'analysis.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    for r in summary:
        print(f"{r['arm']} {r['policy']}: n={r['n_fits']} median={r['median_step']} max={r['max_step']} late={r['late_ge_280_count']} final={r['final_count']}")
    print(f'PASS: {len(fingerprints)} fits, {len(long)} validation measurements; {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase21-dir',type=Path,default=ROOT/'results/asoc_revision/phase21_replication')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/asoc_revision/phase24_optimization_adequacy')
    a=p.parse_args();run(a.phase21_dir,a.output_dir)

if __name__=='__main__':main()
