import tempfile, unittest
from pathlib import Path
import torch
from torch import nn
from scripts import asoc_phase25_published as p
class Fake(nn.Module):
    def __init__(self,c):super().__init__();self.lin=nn.Linear(c.seq_len,c.pred_len)
    def forward(self,x,*args):return self.lin(x[:,:,0]).unsqueeze(-1)
class Tests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(p.jobs()),12);self.assertEqual(len(set(p.jobs())),12);self.assertEqual(sum(k[1]=='vae' for k in p.jobs()),6)
    def test_native_config(self):
        self.assertTrue(p.config('itransformer')['use_norm']);self.assertTrue(p.config('patchtst')['revin']);self.assertEqual(p.config('dlinear')['enc_in'],1)
    def test_adapter_and_backward(self):
        for arch in p.UPSTREAM:
            model=p.factory_for(arch,Fake)('centered',96,24);x=torch.randn(4,96,1);y=model(x);self.assertEqual(tuple(y.shape),(4,24));y.square().mean().backward();self.assertIsNotNone(model.model.lin.weight.grad)
            with self.assertRaises(ValueError):model(torch.randn(4,96,2))
    def test_missing_checkout(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):p.load_upstream('dlinear',Path(d))
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            rs=[]
            for k in p.jobs():
                v=.8 if k[1]=='vae' else 1.
                rs.append(dict(key=k,metrics={f'{b}_{q}':dict(test_mse=v,test_mae=v,best_step=35,val_mse=v) for b in p.BUDGETS for q in p.GRIDS},seconds=1,samples_seen=1))
            p.report(rs,Path(d),{});import pandas as pd
            s=pd.read_csv(Path(d)/'summary.csv');self.assertEqual(len(s),8);self.assertTrue((s.mse_wins==6).all());self.assertTrue((abs(s.hierarchical_median_delta_mse_pct+20)<1e-9).all())
if __name__=='__main__':unittest.main()
