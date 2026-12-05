import tempfile, unittest
from pathlib import Path
import numpy as np
from scripts import asoc_phase23_temporal_uncertainty as p

class Tests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(p.expected_keys()),140)
        self.assertEqual(sum(a=='vae' for _,a,_ in p.expected_keys()),100)
    def test_shared_control_weight(self):
        loss={}
        for s in range(2):
            loss[s,'duplicate_real',-1,'fine','mse']=np.array([3.,4.])+s
            for i in range(2):
                loss[s,'vae',i,'fine','mse']=np.array([1.,2.])+s+i
        np.testing.assert_allclose(p.paired_series(loss,'fine','mse','duplicate_real',range(2),range(2)),[-1.5,-1.5])
    def test_constant_and_shared_draws(self):
        x=np.column_stack([np.arange(17.),-np.arange(17.),np.ones(17)])
        b=p.moving_block_means(x,5,200,7)
        np.testing.assert_allclose(b[:,0],-b[:,1]);np.testing.assert_allclose(b[:,2],1)
        np.testing.assert_array_equal(b,p.moving_block_means(x,5,200,7))
    def test_matches_explicit_non_circular_resampling(self):
        x=np.arange(22.).reshape(11,2); block=4; n=len(x)
        starts=np.random.default_rng(8).integers(0,n-block+1,size=(30,3))
        direct=np.array([np.concatenate([x[i:i+block] for i in row])[:n].mean(axis=0) for row in starts])
        np.testing.assert_allclose(p.moving_block_means(x,block,30,8),direct)
    def test_full_block(self):
        x=np.arange(10.).reshape(5,2)
        np.testing.assert_allclose(p.moving_block_means(x,5,20,1),np.tile(x.mean(axis=0),(20,1)))
    def test_invalid_inputs(self):
        for x,b in [(np.ones((3,1)),4),(np.array([[float('nan')]]),1),(np.ones(3),1)]:
            with self.assertRaises(ValueError): p.moving_block_means(x,b,10,1)
    def test_reject_unexpected_protocol(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'protocol.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'protocol fingerprint'): p.load_records(root)

if __name__=='__main__':unittest.main()
