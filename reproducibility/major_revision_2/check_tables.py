from pathlib import Path
import csv,statistics as S,hashlib,json,math
D=Path(__file__).resolve().parent
if not (D/'table_artifact_index.csv').exists():D=D/'reviewer_data'
def rows(name):
 with (D/name).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def hier(rs,k,pk='pool_seed'):
 pools={}
 for r in rs:pools.setdefault(r[pk],[]).append(float(r[k]))
 return S.median(S.median(v) for v in pools.values())
checks=[]
def eq(label,actual,expected,dec=2):
 if round(actual,dec)!=expected:raise AssertionError((label,actual,expected))
 checks.append({'item':label,'computed':actual,'printed':expected,'decimal_places':dec})
# Table 10 from all paired results, not copied summary.
p=rows('data/V53-T10__paired.csv');w=rows('data/V53-T10__dual_wins.csv')
for d,pol,du,st,ma,win,cc in [('electricity','coarse',-3.86,-4.15,-2.66,93,1.90),('electricity','fine',-3.84,-3.53,-2.70,90,1.95),('weather','coarse',1.66,.77,.84,32,7.67),('weather','fine',.58,1.49,1.29,33,5.46)]:
 base=[r for r in p if r['study']=='replication' and r['domain']==d and r['policy']==pol and r['representation']=='centered']; k=f'T10 {d} {pol}'
 dup=[r for r in base if r['arm']=='vae' and r['reference']=='duplicate_real'];step=[r for r in base if r['arm']=='vae' and r['reference']=='step_baseline'];ctrl=[r for r in base if r['arm']=='duplicate_real' and r['reference']=='step_baseline']; assert len(dup)==len(step)==100 and len(ctrl)==20
 eq(k+' dup MSE',hier(dup,'delta_mse_pct'),du);eq(k+' step MSE',hier(step,'delta_mse_pct'),st);eq(k+' dup MAE',hier(dup,'delta_mae_pct'),ma);eq(k+' control contrast',S.median(abs(float(r['delta_mse_pct'])) for r in ctrl),cc)
 # recompute dual wins by paired seed/pool keys
 sm={(r['rep'],r['pool_seed']):float(r['delta_mse_pct']) for r in step};eq(k+' dual wins',sum(float(r['delta_mse_pct'])<0 and sm[r['rep'],r['pool_seed']]<0 for r in dup),win,0)
# Table 11: compare intervals against stored bootstrap; independently aggregate subperiod means (not redo resampling).
b=rows('data/R2-E23__bootstrap.csv');q=rows('data/R2-E23__subperiods.csv')
for pol,c,mean,intervals in [('coarse','duplicate_real',-.02137,[(-.03471,-.00853),(-.03416,-.00100),(-.03076,.00199)]),('coarse','step_baseline',-.02113,[(-.03400,-.00910),(-.03330,-.00206),(-.02950,.00023)]),('fine','duplicate_real',-.02120,[(-.03132,-.01131),(-.02977,-.00878),(-.02657,-.00760)]),('fine','step_baseline',-.01602,[(-.02653,-.00602),(-.02630,-.00065),(-.02337,.00186)])]:
 k=f'T11 {pol} {c}';r=[r for r in q if r['policy']==pol and r['metric'].lower()=='mse' and r['control']==c];eq(k+' weighted quarter mean',sum(float(x['mean_delta'])*int(x['n_origins']) for x in r)/sum(int(x['n_origins']) for x in r),mean,5)
 for block,(lo,hi) in zip([24,168,336],intervals):
  x=next(r for r in b if r['policy']==pol and r['metric'].lower()=='mse' and r['control']==c and int(r['block_origins'])==block);eq(k+f' {block} low',float(x['ci95_low']),lo,5);eq(k+f' {block} high',float(x['ci95_high']),hi,5)
# Table 12: paired values; identify files by explicit source path, never by filename hash alone.
idx=rows('table_artifact_index.csv')
for a,exp in [('dlinear',[-.53,1.76,1.21,-.68]),('patchtst',[.81,.14,.81,.14]),('itransformer',[-2.51,-.30,-2.51,-.30])]:
 file=next(r['provided_file'] for r in idx if r['source_artifact']==f'phase25_published/{a}/paired.csv');rs=rows(file)
 for (budget,c),expected in zip([(350,'step_baseline'),(350,'duplicate_real'),(1050,'step_baseline'),(1050,'duplicate_real')],exp):
  r=[r for r in rs if int(r['budget'])==budget and r['policy']=='fine' and r['control']==c];assert len(r)==6;eq(f'T12 {a} {budget} {c}',hier(r,'delta_mse_pct'),expected)
# Table 13
rs=rows('data/R2-E26C__paired.csv')
for reg,pol,st,du in [(.25,'coarse',-3.68,2.22),(.25,'fine',6.45,1.71),(1.,'coarse',7.53,7.97),(1.,'fine',2.14,4.95)]:
 for c,expected in [('step_baseline',st),('duplicate_real',du)]:
  r=[r for r in rs if float(r['regime'])==reg and r['policy']==pol and r['control']==c];assert len(r)==4;eq(f'T13 {reg} {pol} {c}',hier(r,'delta_mse_pct'),expected)
# check supplied index files (source digest is not same for redacted metadata)
for r in idx:assert hashlib.sha256((D/r['provided_file']).read_bytes()).hexdigest()==r['sha256'],r['provided_file']
print(json.dumps({'status':'PASS','numeric_checks':len(checks),'index_links':len(idx),'scope':'Tables 10–13 printed values; Table 11 intervals checked against saved bootstrap, not resampled; no independent retraining','checks':checks},indent=2))
