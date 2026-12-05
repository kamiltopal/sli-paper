import unittest
import numpy as np
import pandas as pd
from scripts.asoc_phase26b_weather_clean import repair

class TestRepair(unittest.TestCase):
    def fixture(self):
        grid=pd.date_range('2020-01-01', periods=400, freq='10min')
        x=np.arange(400,dtype=float);x[40:43]=-9999
        idx=np.r_[np.arange(50),49,np.arange(50,70),np.arange(72,400)]
        return grid[idx],x[idx],199,249

    def test_repair_and_boundaries(self):
        d,x,t1,t2=self.fixture()
        g,a,f,donor,dup,b,e,t=repair(d,x,t1,t2,{1.:0})
        self.assertEqual(len(g),400);self.assertEqual(int(dup.sum()),1)
        self.assertEqual(int((f==1).sum()),3);self.assertEqual(int((f==2).sum()),2)
        np.testing.assert_array_equal(a[40:43],[39,39,39]);np.testing.assert_array_equal(a[70:72],[69,69])
        np.testing.assert_array_equal(a[e:],x[t1:]);self.assertEqual(g[t],d[t2]);self.assertTrue((donor[f!=0]<np.flatnonzero(f)).all())

    def test_future_sentinel_rejected(self):
        d,x,t1,t2=self.fixture();x[t1]=-9999
        with self.assertRaisesRegex(ValueError,'validation/test'):repair(d,x,t1,t2,{1.:0})

    def test_excluded_donor_rejected(self):
        d,x,t1,t2=self.fixture()
        with self.assertRaisesRegex(ValueError,'excluded history'):repair(d,x,t1,t2,{.25:40})

    def test_first_missing_rejected(self):
        d,x,t1,t2=self.fixture();x[0]=-9999
        with self.assertRaisesRegex(ValueError,'preceding observation'):repair(d,x,t1,t2,{1.:0})

    def test_offgrid_rejected(self):
        d,x,t1,t2=self.fixture();d=d.to_series(index=np.arange(len(d)));d.iloc[2]+=pd.Timedelta(minutes=1)
        with self.assertRaisesRegex(ValueError,'Off-grid'):repair(d,x,t1,t2,{1.:0})

if __name__=='__main__':unittest.main()
