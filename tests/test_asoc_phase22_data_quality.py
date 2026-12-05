import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import asoc_phase22_data_quality as a

class TestAudit(unittest.TestCase):
    def test_fill_sources(self):
        np.testing.assert_array_equal(a.fill_sources(np.array([np.nan,np.nan,1.,np.nan,2.,np.nan])),[2,2,2,2,4,4])
        np.testing.assert_array_equal(a.fill_sources(np.full(3,np.nan)),[-1,-1,-1])
    def test_future_crossing(self):
        v=np.full(2000,np.nan);v[1500:]=2.;v[1600]=np.nan;v[1700]=-9999
        dates=pd.Series(pd.date_range('2020-01-01',periods=len(v),freq='h'))
        q=a.column_audit(v,dates)
        self.assertEqual(q['future_fill'],1500)
        self.assertEqual(q['regimes']['1.0']['future_split_crossing']['train'],1400)
        self.assertEqual(q['regimes']['0.1']['sentinel']['test'],1)
        self.assertEqual(q['imputations'][-1]['source_row0'],1599)
    def test_historical_rebuild_and_no_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'weather').mkdir();n=2000;v=np.arange(n,dtype=float);v[50]=-9999
            raw=pd.DataFrame({'date':pd.date_range('2020-01-01',periods=n,freq='10min'),'OT':v,'x':v*2,'y':v*3})
            p=root/'weather/weather.csv';raw.to_csv(p,index=False)
            x,_,_=a.benchmark(pd.read_csv(p));np.save(root/'weather.npy',x)
            before=(a.sha(p),a.sha(root/'weather.npy'))
            q=a.audit_domain('weather',root)
            self.assertTrue(q['raw_matches_prepared']);self.assertFalse(q['errors'])
            self.assertEqual(q['regimes']['0.1']['prepared_target_sentinel_counts']['excluded'],1)
            self.assertEqual(q['regimes']['1.0']['prepared_target_sentinel_counts']['train'],1)
            self.assertEqual(before,(a.sha(p),a.sha(root/'weather.npy')))
            np.save(root/'weather.npy',x+1);self.assertTrue(a.audit_domain('weather',root)['errors'])
    def test_epias_duplicate_and_gap(self):
        raw=pd.DataFrame({'Tarih':['01.01.2020']*4,'Saat':['00:00','00:00','01:00','03:00'],'PTF (TL)':['1,0','2,0','3,0','4,0']})
        arr,d,q=a.epias(raw);self.assertEqual(arr[:,0].tolist(),[1,3,4]);self.assertEqual(q['duplicate_price_conflicts'],1)
        self.assertEqual(a.chronology(d,60)['irregular_intervals'],1)
    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp: self.assertEqual(len(a.audit_domain('traffic',Path(tmp))['errors']),2)

if __name__=='__main__': unittest.main()
