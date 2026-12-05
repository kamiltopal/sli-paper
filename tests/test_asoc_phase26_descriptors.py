import unittest
import numpy as np
import pandas as pd
from scripts.asoc_phase26_descriptors import rank_corr,h4_audit,omega_audit,historical_fidelity

class Tests(unittest.TestCase):
    def test_rank_ties(self):
        self.assertAlmostEqual(rank_corr([1,1,2],[3,3,1]),-1.)
        self.assertTrue(np.isnan(rank_corr([1,1,1],[1,2,3])))
    def test_h4_no_positive_class(self):
        rows=[]
        for pol in ('h4_validation','always','never','if_scarce','oracle_test_only'):
            sel=pol=='always'
            rows.append(dict(file='a',series_seed=0,regime=.1,arch='x',generator='vae',policy=pol,base_test_mse=1.,aug_test_mse=1.1,delta_pct=10.,selected_augment=sel,realized_delta_pct=10. if sel else 0.))
        df=pd.DataFrame(rows);a=h4_audit(df,'test',1)
        self.assertTrue(a.balanced_accuracy.isna().all());self.assertEqual(a.loc[a.policy=='never','tn'].iloc[0],1)
        df.loc[0,'realized_delta_pct']=1.
        with self.assertRaises(ValueError):h4_audit(df,'test',1)
    def test_omega_balanced(self):
        rows=[]
        for a in ('patchtst','itransformer'):
            for r in (.1,1.):
                for om,n in ((.2,2),(.5,4),(.8,2)):
                    for s in range(n):rows.append(dict(arch=a,regime=r,omega=om,file=f'om{om}_plain_s{s}.npy',dup=s,step=s+1))
        d=pd.DataFrame(rows);ref=d.groupby(['arch','regime','omega']).agg(n_series=('dup','size'),dup_pct=('dup','median'),step_pct=('step','median')).reset_index()
        b,p=omega_audit(d,ref);self.assertEqual(len(b),24);self.assertEqual(len(p),16);self.assertTrue((b[b.scope=='common_seeds_0_1'].n_series==2).all())
        with self.assertRaises(ValueError):omega_audit(d.iloc[:-1],ref)
    def test_reconstructed_provenance(self):
        with self.assertRaises(ValueError):historical_fidelity(pd.DataFrame())

if __name__=='__main__':unittest.main()
