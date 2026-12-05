import contextlib, tempfile, unittest, random
from pathlib import Path
import numpy as np
import torch
from scripts import asoc_phase24b_long_budget as p


def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)

def loader(pair,batch,shuffle):
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*[torch.as_tensor(x) for x in pair]),batch_size=batch,shuffle=shuffle)

@contextlib.contextmanager
def rng():
    py=random.getstate();n=np.random.get_state();t=torch.get_rng_state()
    try:yield
    finally:random.setstate(py);np.random.set_state(n);torch.set_rng_state(t)

@torch.no_grad()
def evaluate(model,pair,batch,device):
    model.eval();e=torch.cat([model(x)-y for x,y in loader(pair,batch,False)])
    random.random();np.random.rand();torch.rand(1)
    return float(e.square().mean()),float(e.abs().mean())

class Toy(torch.nn.Module):
    def __init__(self,l,h):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(l,8),torch.nn.Dropout(.2),torch.nn.Linear(8,h))
    def forward(self,x):return self.net(x)

class Tests(unittest.TestCase):
    def test_jobs(self):
        j=p.jobs();self.assertEqual(len(set(j)),20);self.assertEqual(sum(a=='vae' for _,a,_ in j),10)
        self.assertEqual(sum(a=='duplicate_real' for _,a,_ in j),5)
    def test_nested_prefix(self):
        g=np.random.default_rng(3);pair=(g.normal(size=(12,8,1)).astype('float32'),g.normal(size=(12,3)).astype('float32'))
        kw=dict(factory=lambda _,l,h:Toy(l,h),seed_everything=seed,loader=loader,evaluate=evaluate,isolated_rng=rng,grids={'fine':1,'coarse':2},batch_size=4)
        a,t,c,_,_=p.fit_nested(pair,pair,pair,0,torch.device('cpu'),budgets=(4,8),**kw)
        b,u,d,_,_=p.fit_nested(pair,pair,pair,0,torch.device('cpu'),budgets=(4,),**kw)
        self.assertEqual(c[:4],d)
        for q in ('fine','coarse'):
            self.assertEqual(a['4_'+q],b['4_'+q]);np.testing.assert_array_equal(t['4_'+q+'_mse'],u['4_'+q+'_mse'])
            self.assertLessEqual(a['8_'+q]['val_mse'],a['4_'+q]['val_mse'])
    def test_bad_grid(self):
        with self.assertRaises(ValueError):p.fit_nested(None,None,None,0,torch.device('cpu'),factory=None,seed_everything=None,loader=None,evaluate=None,isolated_rng=None,budgets=(3,8),grids={'fine':1,'coarse':2})
    def test_verify_and_tamper(self):
        curve=[[i,1+(i-35)**2/10000] for i in range(5,1051,5)];ori=np.arange(3);loss=np.array([1.,2.,3.]);metrics={};arrays={}
        for b in p.BUDGETS:
            for q in p.GRIDS:
                k=f'{b}_{q}';metrics[k]=dict(best_step=35,val_mse=1,test_mse=2,test_mae=2);arrays[k+'_mse']=loss;arrays[k+'_mae']=loss
        with tempfile.TemporaryDirectory() as d:
            op=Path(d)/'o.npz';np.savez(op,origin=ori,**arrays);r=dict(curve=curve,metrics=metrics,origin_sha256=p.p23.sha(op));p.verify_result(r,op,ori)
            r['metrics']['350_fine']['best_step']=40
            with self.assertRaises(ValueError):p.verify_result(r,op,ori)
    def test_report(self):
        records=[]
        for s,a,pool in p.jobs():
            v=.9 if a=='vae' else 1.;metrics={f'{b}_{q}':dict(test_mse=v,test_mae=v,val_mse=v,best_step=35) for b in p.BUDGETS for q in p.GRIDS}
            records.append(dict(key=[s,a,pool],metrics=metrics,prefix_close=True,prefix_max_abs=0))
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);p.report(records[:3],out,{});self.assertFalse((out/'summary.csv').exists());p.report(records,out,{})
            import csv
            with (out/'summary.csv').open() as f:r=list(csv.DictReader(f))
            self.assertEqual(len(r),8);self.assertAlmostEqual(float(r[0]['hierarchical_median_delta_mse_pct']),-10);self.assertEqual(int(r[0]['n_pairs']),10)

if __name__=='__main__':unittest.main()
