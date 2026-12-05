"""Round 2 Weather target-only causal repair, separate from historical data."""
from __future__ import annotations
import argparse, hashlib, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

VERSION = 'phase26b_weather_clean_v1'
RAW_SHA = '34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63'
NPY_SHA = 'bf5014da5724795b91ce862de5245018568064b86daa5ad49b207ecb76b81a03'
REGIMES = (.1, .25, 1.)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repair(dates, target, t1, t2, starts):
    """Preserve original split timestamps; repair training only, from past observations."""
    dates = pd.DatetimeIndex(dates).as_unit('ns')
    target = np.asarray(target, dtype=np.float64)
    need(len(dates) == len(target) and 0 < t1 < t2 < len(dates), 'Bad source or boundaries')
    need(not dates.hasnans and dates.is_monotonic_increasing and dates.tz is None, 'Invalid chronology')
    need(np.isfinite(target).all(), 'Unexpected nonfinite raw target')
    step = pd.Timedelta(minutes=10)
    grid = pd.date_range(dates[0], dates[-1], freq=step).as_unit('ns')
    need(dates.isin(grid).all(), 'Off-grid observations')
    train_end, test_start = dates[t1], dates[t2]
    duplicate = dates.duplicated(keep='first')
    need(not duplicate[t1:].any(), 'Duplicate outside training')
    series = pd.Series(target[~duplicate], index=dates[~duplicate]).reindex(grid)
    flags = np.where(series.isna(), 2, np.where(series == -9999, 1, 0)).astype(np.uint8)
    need(not flags[grid >= train_end].any(), 'Refuse to repair validation/test targets')
    observed = series.mask(flags != 0)
    fixed = observed.ffill()
    need(not fixed.isna().any(), 'No preceding observation; cannot causally fill')
    donor = pd.Series(np.where(flags == 0, np.arange(len(grid)), np.nan), index=grid).ffill().to_numpy(dtype=np.int64)
    need((donor[flags != 0] < np.flatnonzero(flags)).all(), 'Noncausal donor')
    # Every training slice must be self-contained, including repair provenance.
    end = int(grid.get_loc(train_end)); test = int(grid.get_loc(test_start))
    bounds = {}
    for regime, old in starts.items():
        start = int(grid.get_loc(dates[old])); repaired = np.flatnonzero(flags[start:end])+start
        need((donor[repaired] >= start).all(), 'Repair uses excluded history for regime '+str(regime))
        x = fixed.to_numpy(dtype=np.float32)[start:end]
        need(len(x) >= 120 and x.std() > 0, 'Invalid training slice')
        bounds[str(regime)] = dict(old_train_start=int(old), train_start=start, train_end=end,
            train_start_time=str(grid[start]), train_end_exclusive=str(train_end),
            n_train=len(x), sentinel_filled=int((flags[start:end]==1).sum()),
            gaps_filled=int((flags[start:end]==2).sum()),
            mean=float(x.astype(np.float64).mean()), sd=float(x.astype(np.float64).std()),
            windows=len(x)-119)
    values = fixed.to_numpy(dtype=np.float32)
    need(np.array_equal(values[end:],target[t1:].astype(np.float32)), 'Validation/test values changed')
    need(grid[end:].equals(dates[t1:]), 'Validation/test timestamps changed')
    return grid, values, flags, donor, duplicate, bounds, end, test


def prepare(raw, historical, output):
    need(sha(raw)==RAW_SHA and sha(historical)==NPY_SHA, 'Historical input SHA mismatch')
    frame=pd.read_csv(raw, usecols=['date','OT']); dates=pd.to_datetime(frame.date,format='mixed',errors='raise')
    target=pd.to_numeric(frame.OT,errors='raise').to_numpy(dtype=np.float64)
    old=np.load(historical,allow_pickle=False)
    need(old.shape==(52696,3) and old.dtype==np.float32 and np.array_equal(old[:,0],target.astype(np.float32)), 'Historical target mismatch')
    starts={.1:33198,.25:27665,1.:0}; t1,t2=36887,42156
    grid,x,flags,donor,duplicate,bounds,end,test=repair(dates,target,t1,t2,starts)
    need(int(duplicate.sum())==1 and int((flags==1).sum())==50 and int((flags==2).sum())==9,'Unexpected repair counts')
    need([bounds[str(r)]['sentinel_filled'] for r in REGIMES]==[0,16,50],'Unexpected regime sentinel counts')
    need([bounds[str(r)]['gaps_filled'] for r in REGIMES]==[0,0,9],'Unexpected regime gap counts')
    need(np.array_equal(x[bounds['0.1']['train_start']:],old[33198:,0]),'10% target segment changed')
    need(not output.exists(),'Output exists; use a separate output path')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        p=Path(tmp)/'output';p.mkdir()
        np.savez_compressed(p/'weather_target_clean.npz', target=x[:,None],timestamp_ns=grid.as_unit('ns').asi8,repair_flag=flags,donor_index=donor)
        rows=[dict(timestamp=str(grid[i]), reason='sentinel' if flags[i]==1 else 'missing_timestamp', donor_timestamp=str(grid[donor[i]]), repaired_value=float(x[i])) for i in np.flatnonzero(flags)]
        pd.DataFrame(rows).to_csv(p/'repairs.csv',index=False)
        pd.DataFrame({'raw_row0':np.flatnonzero(duplicate),'timestamp':dates[duplicate].astype(str),'discarded_target':target[duplicate]}).to_csv(p/'duplicates.csv',index=False)
        audit=dict(version=VERSION,source_raw_sha256=sha(raw),source_historical_npy_sha256=sha(historical),source_script_sha256=sha(__file__),numpy=np.__version__,pandas=pd.__version__,policy='target-only; keep first duplicate; 10-minute reindex; causal previous-observation fill in training only',old_rows=len(target),clean_rows=len(x),train_end=end,test_start=test,validation_start_time=str(grid[end]),test_start_time=str(grid[test]),validation_target_and_timestamps_unchanged=True,test_target_and_timestamps_unchanged=True,scarce_10pct_target_unchanged=True,regimes=bounds,duplicate_rows_removed=int(duplicate.sum()),sentinel_filled=int((flags==1).sum()),missing_timestamps_filled=int((flags==2).sum()),status='preprocessing_only_not_forecasting_evidence')
        audit['output_sha256']={f.name:sha(f) for f in p.iterdir()}
        (p/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True),encoding='utf-8');p.rename(output)
    return audit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=Path('data/real'))
    ap.add_argument('--output',type=Path,default=Path('results/asoc_revision/phase26b_weather_clean'))
    a=ap.parse_args(); audit=prepare(a.data_dir/'weather'/'weather.csv',a.data_dir/'weather.npy',a.output)
    print(json.dumps(audit['regimes'],indent=2));print('PASS: Weather training-only repair; historical inputs untouched; no forecasting performed')

if __name__=='__main__':main()
