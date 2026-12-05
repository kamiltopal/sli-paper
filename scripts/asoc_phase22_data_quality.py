"""Read-only Round 2 preprocessing audit; no training or source repair."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {'weather': ('weather/weather.csv', 10),
           'traffic': ('traffic/traffic.csv', 60),
           'electricity': ('electricity/ETTh1.csv', 60),
           'epias': ('epias/ptf.csv', 60)}
REGIMES = (.1, .25, 1.)
SENTINEL = -9999  # known Weather code; other undocumented codes are not inferred


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def splits(n, regime):
    # Match src.data.chrono_split/apply_regime (including float arithmetic).
    t1, t2 = int(n * .7), int(n * (.7 + .1))
    start = max(0, min(int(t1 - regime * t1), t1 - 96 - 1))
    return {'excluded': (0, start), 'train': (start, t1),
            'validation': (t1, t2), 'test': (t2, n)}


def counts(mask, regions):
    return {k: int(np.count_nonzero(mask[a:b])) for k, (a, b) in regions.items()}


def positions(mask, dates):
    return [{'row0': int(i), 'timestamp': str(dates.iloc[i])}
            for i in np.flatnonzero(mask)]


def fill_sources(v):
    """Source row for historical ffill().bfill(); -1 means unresolved."""
    valid = ~np.isnan(v)
    idx = np.arange(len(v))
    prev = np.maximum.accumulate(np.where(valid, idx, -1))
    if valid.any():
        prev[prev < 0] = np.flatnonzero(valid)[0]
    return prev


def column_audit(v, dates):
    v = np.asarray(v, dtype=np.float64)
    missing = np.isnan(v)
    sentinel = v == SENTINEL
    inf = np.isinf(v)
    source = fill_sources(v)
    future = missing & (source > np.arange(len(v)))
    result = {'missing_or_coercion': int(missing.sum()), 'sentinel_minus9999': int(sentinel.sum()),
              'infinite': int(inf.sum()), 'future_fill': int(future.sum()),
              'unresolved_missing': int((missing & (source < 0)).sum()),
              'missing_locations': positions(missing, dates),
              'sentinel_locations': positions(sentinel, dates),
              'infinite_locations': positions(inf, dates),
              'imputations': [{'row0': int(i), 'source_row0': int(source[i]),
                               'timestamp': str(dates.iloc[i]),
                               'source_timestamp': str(dates.iloc[source[i]]) if source[i] >= 0 else None,
                               'method': 'unresolved' if source[i] < 0 else ('bfill' if future[i] else 'ffill')}
                              for i in np.flatnonzero(missing)]}
    result['regimes'] = {}
    for r in REGIMES:
        reg = splits(len(v), r)
        start, t1 = reg['train']; t2 = reg['validation'][1]
        ix = np.arange(len(v))
        # Separate forecast-information risk (any future fill) from split crossing.
        crossing = future & (((ix < t1) & (source >= t1)) | ((ix < t2) & (source >= t2)))
        older = missing & (ix >= start) & (source >= 0) & (source < start)
        result['regimes'][str(r)] = dict(missing=counts(missing, reg), sentinel=counts(sentinel, reg),
            infinite=counts(inf, reg), future_fill=counts(future, reg),
            future_split_crossing=counts(crossing, reg), fill_from_excluded_history=counts(older, reg))
    return result


def chronology(dates, minutes):
    d = dates.reset_index(drop=True)
    diff = d.diff()
    irregular = diff.notna() & (diff != pd.Timedelta(minutes=minutes))
    events = [{'row0': int(i), 'previous': str(d.iloc[i-1]), 'current': str(d.iloc[i]),
               'delta_minutes': float(diff.iloc[i].total_seconds()/60)} for i in np.flatnonzero(irregular)]
    return {'first': str(d.iloc[0]), 'last': str(d.iloc[-1]), 'invalid': int(d.isna().sum()),
            'duplicates': int(d.duplicated().sum()), 'backwards': int((diff < pd.Timedelta(0)).sum()),
            'irregular_intervals': len(events), 'events': events,
            'active_irregular_intervals': {str(r): int(sum(e['row0'] > splits(len(d),r)['train'][0] for e in events)) for r in REGIMES}}


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    if not len(v) or not np.isfinite(v).all():
        return None
    return {'n': len(v), 'mean': float(v.mean()), 'sd': float(v.std())}


def benchmark(raw):
    date_col = next(c for c in raw.columns if c.lower() == 'date')
    dates = pd.to_datetime(raw[date_col], errors='coerce').reset_index(drop=True)
    num = raw.drop(columns=[c for c in raw.columns if c.lower() == 'date']).apply(pd.to_numeric, errors='coerce')
    filled = num.ffill().bfill()
    target = 'OT' if 'OT' in filled else filled.columns[-1]
    tr = filled.iloc[:int(len(filled)*.7)]
    aux = tr.drop(columns=[target]).apply(lambda c: tr[target].corr(c)).abs().sort_values(ascending=False).index[:2].tolist()
    selected = [target] + aux
    # Count all columns, retain locations for every anomalous column, and detail selected columns even when clean.
    columns = {}
    for c in num:
        v = num[c].to_numpy(dtype=np.float64)
        if c in selected or np.isnan(v).any() or np.isinf(v).any() or (v == SENTINEL).any():
            columns[str(c)] = column_audit(v, dates)
            columns[str(c)]['raw_null'] = int(raw[c].isna().sum())
            columns[str(c)]['numeric_coercion_nonnull'] = int((num[c].isna() & raw[c].notna()).sum())
    return filled[selected].to_numpy(dtype=np.float32), dates, {'policy': 'numeric coercion -> full-series ffill then bfill -> full-train correlation selection',
            'target': str(target), 'selected_columns': list(map(str, selected)), 'numeric_column_count': len(num.columns),
            'column_audit': columns, 'omitted_columns_have_no_detected_missing_inf_or_minus9999': True,
            'covariate_selection_uses_full_70pct_training_even_for_scarce_regime': True}


def epias(raw):
    # Reproduce prepare_real.load_epias exactly; audit removed rows separately.
    dates = pd.to_datetime(raw['Tarih'] + ' ' + raw['Saat'], format='%d.%m.%Y %H:%M')
    tl = next(c for c in raw.columns if 'TL' in c)
    prices = raw[tl].str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)
    source = pd.DataFrame({'dt': dates, 'ptf': prices})
    valid = source.dropna(); duplicate = valid.duplicated('dt', keep='first')
    kept = valid.loc[~duplicate].reset_index(drop=True)
    d = kept.dt
    arr = np.stack([kept.ptf.to_numpy(), np.sin(2*np.pi*d.dt.hour.to_numpy()/24), d.dt.dayofweek.to_numpy()/6.0], axis=1).astype(np.float32)
    ca = column_audit(kept.ptf.to_numpy(), d)
    return arr, d, {'policy': 'drop missing date/price; keep first timestamp; no imputation', 'target': tl,
        'selected_columns': [tl, 'hour_sin', 'weekday_scaled'], 'raw_missing_date': int(dates.isna().sum()),
        'raw_missing_price': int(prices.isna().sum()), 'dropped_null_rows0': [int(i) for i in source.index[source.isna().any(axis=1)]],
        'dropped_duplicate_rows0': [int(i) for i in valid.index[duplicate]],
        'duplicate_price_conflicts': int((valid.loc[duplicate,'ptf'].to_numpy() != valid.drop_duplicates('dt').set_index('dt').loc[valid.loc[duplicate,'dt'],'ptf'].to_numpy()).sum()),
        'raw_sentinel_locations': positions(prices.to_numpy()==SENTINEL, dates), 'column_audit': {tl: ca}}


def audit_domain(domain, root):
    relative, minutes = DOMAINS[domain]
    raw_path, npy_path = root/relative, root/f'{domain}.npy'
    result = {'domain': domain, 'raw_path': str(raw_path), 'prepared_path': str(npy_path), 'errors': []}
    for p in (raw_path, npy_path):
        if not p.is_file(): result['errors'].append(f'Missing {p}')
    if result['errors']: return result
    result.update(raw_sha256=sha(raw_path), prepared_sha256=sha(npy_path))
    raw = pd.read_csv(raw_path, sep=';', dtype=str) if domain == 'epias' else pd.read_csv(raw_path)
    rebuilt, dates, details = epias(raw) if domain == 'epias' else benchmark(raw)
    saved = np.load(npy_path, allow_pickle=False)
    equal = saved.dtype == np.float32 and saved.shape == rebuilt.shape and np.array_equal(saved, rebuilt, equal_nan=True)
    result.update(raw_rows=len(raw), prepared_shape=list(saved.shape), raw_matches_prepared=bool(equal),
                  preparation=details, chronology=chronology(dates, minutes))
    if not equal: result['errors'].append('Historical raw-to-NPY reconstruction mismatch')
    if saved.ndim != 2 or saved.shape[0] != len(dates) or saved.shape[1] != 3:
        result['errors'].append('Unexpected prepared shape'); return result
    if not np.isfinite(saved).all(): result['errors'].append('Prepared data contains nonfinite values')
    result['regimes'] = {}
    for r in REGIMES:
        reg = splits(len(saved), r); a,b=reg['train']; target=saved[:,0]
        result['regimes'][str(r)] = {'regions_row0_half_open': reg,
            'prepared_target_sentinel_counts': counts(target==SENTINEL, reg),
            'train_stats_historical': stats(target[a:b]),
            'historical_float32_scaler': {'mean': float(target[a:b].mean()), 'sd': float(target[a:b].std() + np.float32(1e-8))} if b>a and np.isfinite(target[a:b]).all() else None,
            'train_stats_excluding_minus9999_diagnostic_only': stats(target[a:b][target[a:b]!=SENTINEL]),
            'selected_prepared_channel_sentinel_counts': [counts(saved[:,i]==SENTINEL, reg) for i in range(3)]}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=ROOT/'data/real')
    ap.add_argument('--output', type=Path, default=ROOT/'results/asoc_revision/phase22_data_quality/audit.json')
    args = ap.parse_args()
    out=args.output.resolve(); allowed=(ROOT/'results/asoc_revision/phase22_data_quality').resolve()
    if not out.is_relative_to(allowed) or out.suffix.lower() != '.json': ap.error('Output must be a new JSON under results/asoc_revision/phase22_data_quality')
    if out.exists(): ap.error('Output exists; use a new --output filename')
    rows=[]
    for domain in DOMAINS:
        try: r=audit_domain(domain,args.data_dir)
        except (ValueError, OSError, KeyError, StopIteration, TypeError, IndexError) as e:
            r={'domain':domain,'errors':[f'{type(e).__name__}: {e}']}
        rows.append(r)
        print(domain, 'reconstructed=',r.get('raw_matches_prepared'), 'errors=',r['errors'], flush=True)
        for regime,q in r.get('regimes',{}).items():
            ca=r['preparation']['column_audit'][r['preparation']['target']]['regimes'][regime]
            print(' ',regime,'target sentinel:',q['prepared_target_sentinel_counts'],
                  'target missing:',ca['missing'],'future fill:',ca['future_fill'],
                  'irregular active:',r['chronology']['active_irregular_intervals'][regime],flush=True)
    report={'phase':'22_data_quality_v1','reviewer_ids':['ROUND2-R2.1','ROUND2-R6.7'],
            'scope':'historical preprocessing reconstruction; not a clean dataset or approval of historical evidence',
            'known_sentinel':SENTINEL,'domains':rows,'complete':all(not r['errors'] for r in rows)}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    print('Report:',out,'complete:',report['complete'])
    return 0 if report['complete'] else 2

if __name__=='__main__': raise SystemExit(main())
