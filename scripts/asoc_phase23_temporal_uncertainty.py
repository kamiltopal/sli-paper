"""Round 2 R2.2: conditional temporal inference on saved Phase 21 ETTh1 losses.
CPU only; never edits source records, models, pools or datasets.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_ID = '8e16613654a78ad3fbdf7a00facd40037b4d2c8d0b7ac8ed46e6a0aeeac34d54'
N, FIRST = 3462, 13935  # verified below against protocol and origin files
POLICIES = ('coarse', 'fine')
METRICS = ('mse', 'mae')
CONTROLS = ('duplicate_real', 'step_baseline')
BLOCKS = (24, 168, 336)
B, SEED = 10000, 2302


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def expected_keys():
    return {(s, a, p) for s in range(20) for a,p in
            [('step_baseline', -1), ('duplicate_real', -1)] + [('vae', i) for i in range(5)]}


def load_records(root):
    protocol = json.loads((root/'protocol.json').read_text(encoding='utf-8-sig'))
    cid = hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(cid == CONFIG_ID, 'Unexpected Phase 21 protocol fingerprint')
    keys = expected_keys()
    files = set((root/'records').glob('replication_electricity_centered_*.json'))
    expected = {root/'records'/f'replication_electricity_centered_{s}_{a}_{p}.json' for s,a,p in keys}
    require(files == expected, 'ETTh1 record grid is incomplete or contains unexpected jobs')
    # Same prepared data, origin indices and pool files for every relevant record.
    origin = np.arange(FIRST, FIRST+N)
    losses, fingerprints, pools = {}, [], {}
    for s,a,p in sorted(keys):
        path = root/'records'/f'replication_electricity_centered_{s}_{a}_{p}.json'
        r = json.loads(path.read_text(encoding='utf-8-sig'))
        require(r['key'] == ['replication','electricity','centered',s,a,p] and r['config_id']==cid,
                f'Wrong run key/config: {path.name}')
        require(r['optimizer_steps']==350 and r['data_sha256']==protocol['data_sha256']['electricity']
                and r['raw_sha256']==protocol['raw_sha256']['electricity'], 'Budget/data fingerprint mismatch')
        if a=='vae':
            pool = root/'pools'/f'electricity_vae_p{p}.npz'
            require(r['pool_file']==f'{root.name}/pools/{pool.name}', 'Unexpected pool path')
            if p not in pools:
                pools[p] = sha(pool)
            require(r['pool_sha256']==pools[p], 'Pool hash mismatch')
        else:
            require(not r['pool_sha256'] and not r['pool_file'], 'Control unexpectedly refers to synthetic pool')
        op = root/'origins'/f'replication_electricity_centered_{s}_{a}_{p}.npz'
        require(r['origin_file']==f'origins/{op.name}' and sha(op)==r['origin_sha256'], 'Origin file/hash mismatch')
        with np.load(op, allow_pickle=False) as z:
            require(np.array_equal(z['origin'], origin), 'Origin alignment mismatch')
            for policy in POLICIES:
                for metric in METRICS:
                    v = z[f'{policy}_{metric}'].astype(np.float64)
                    require(v.shape==(N,) and np.isfinite(v).all() and (v>=0).all(), 'Invalid origin loss')
                    require(np.isclose(v.mean(), r['metrics'][policy]['test_'+metric], rtol=1e-10, atol=1e-12), 'Stored aggregate mismatch')
                    losses[s,a,p,policy,metric] = v
        fingerprints.append({'record':path.name,'record_sha256':sha(path),'origin_sha256':r['origin_sha256'], 'pool_sha256':r['pool_sha256']})
    return origin, losses, fingerprints, pools


def paired_series(losses, policy, metric, control, seeds=range(20), pools=range(5)):
    # Equal weight per seed and per pool. A control is shared across pools;
    # subtract once per seed after averaging its five VAE series.
    return np.mean([np.mean([losses[s,'vae',p,policy,metric] for p in pools],axis=0)
                    -losses[s,control,-1,policy,metric] for s in seeds],axis=0)


def moving_block_means(x, block, draws, seed):
    """Non-circular moving block bootstrap, shared draws across columns.
    Sample overlapping contiguous blocks with replacement, truncate the final
    block to keep exactly n observations. Prefix sums avoid large arrays.
    """
    x = np.asarray(x,dtype=np.float64)
    require(x.ndim==2 and np.isfinite(x).all() and 1<=block<=len(x) and draws>0,'Invalid bootstrap input')
    n = len(x)
    k, rem = divmod(n,block)
    rng = np.random.default_rng(seed)
    prefix = np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)])
    full = prefix[block:]-prefix[:-block]
    starts = rng.integers(0,n-block+1,size=(draws,k+bool(rem)))
    total = full[starts[:,:k]].sum(axis=1)
    if rem:
        last = starts[:,-1]
        total += prefix[last+rem]-prefix[last]
    return total/n


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run(root, out):
    origin, losses, fingerprints, pools = load_records(root)
    labels = [(q,m,c) for q in POLICIES for m in METRICS for c in CONTROLS]
    x = np.column_stack([paired_series(losses,*l) for l in labels])
    rows, sub = [], []
    for block in BLOCKS:
        b = moving_block_means(x,block,B,SEED+block)
        ci = np.quantile(b,[.025,.975],axis=0)
        for j,(q,m,c) in enumerate(labels):
            rows.append(dict(policy=q,metric=m,control=c,block_origins=block,primary=block==168,
                             n_origins=len(origin),n_seeds=20,n_pools=5,bootstrap_reps=B,
                             mean_delta=float(x[:,j].mean()),ci95_low=float(ci[0,j]),ci95_high=float(ci[1,j])))
    for i, ix in enumerate(np.array_split(np.arange(len(origin)),4),1):
        for j,(q,m,c) in enumerate(labels):
            sub.append(dict(policy=q,metric=m,control=c,subperiod=i,origin_first=int(origin[ix[0]]),
                            origin_last=int(origin[ix[-1]]),n_origins=len(ix),mean_delta=float(x[ix,j].mean())))
    # Never overwrite an existing result, nor write into the source directory.
    require(not out.exists(),'Output already exists; choose a new output directory')
    require(root.resolve() not in out.resolve().parents and out.resolve()!=root.resolve(),'Output must be outside source archive')
    out.mkdir(parents=True)
    write_csv(out/'bootstrap.csv',rows);write_csv(out/'subperiods.csv',sub)
    write_csv(out/'source_index.csv',fingerprints)
    write_csv(out/'paired_origin_means.csv',[dict(origin=int(o),**{'_'.join(l):float(v) for l,v in zip(labels,row)}) for o,row in zip(origin,x)])
    meta=dict(phase='23_temporal_uncertainty_v1',reviewer='ROUND2-R2.2',config_id=CONFIG_ID,
              protocol_sha256=sha(root/'protocol.json'),pool_sha256=pools,records=len(fingerprints),
              n_origins=len(origin),seed=SEED,replicates=B,blocks=BLOCKS,primary_block=168,
              method='noncircular moving block percentile intervals; shared draws; equal seed/pool weights',
              estimand='mean over test origins of seed-averaged (pool-averaged VAE minus shared real control) loss',
              scope='fixed trained models and observed test period; pointwise descriptive intervals, not independent seed/pool inference or cross-domain generalization',
              design_status='post-review analysis of existing predictions; not prospective preregistration',
              numpy=np.__version__,script_sha256=sha(Path(__file__)))
    (out/'analysis.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    for r in rows:
        if r['primary']:
            print(f"{r['policy']} {r['metric']} vs {r['control']}: {r['mean_delta']:.6f} [{r['ci95_low']:.6f}, {r['ci95_high']:.6f}]")
    print(f'PASS: {len(fingerprints)} records, {len(origin)} origins; {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase21-dir',type=Path,default=ROOT/'results/asoc_revision/phase21_replication')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/asoc_revision/phase23_temporal_uncertainty')
    a=p.parse_args();run(a.phase21_dir,a.output_dir)


if __name__=='__main__': main()
