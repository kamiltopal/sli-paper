import copy, tempfile, unittest
from pathlib import Path
import numpy as np
from scripts import asoc_phase24_optimization_adequacy as p


def example():
    v=(p.STEPS-35.)**2/10000+1
    return dict(curve=np.column_stack([p.STEPS,v]).tolist(),metrics={q:dict(best_step=35,val_mse=1.) for q in ('coarse','fine')})


class Tests(unittest.TestCase):
    def test_valid_curve(self):
        v,r=p.inspect_curve(example());self.assertEqual(len(v),70);self.assertEqual(r['fine']['best_step'],35);self.assertFalse(r['fine']['late_checkpoint'])
    def test_wrong_grid(self):
        r=example();r['curve'][0][0]=4
        with self.assertRaises(ValueError):p.inspect_curve(r)
    def test_nonfinite(self):
        r=example();r['curve'][0][1]=float('nan')
        with self.assertRaises(ValueError):p.inspect_curve(r)
    def test_wrong_checkpoint(self):
        r=example();r['metrics']['fine']['best_step']=40
        with self.assertRaises(ValueError):p.inspect_curve(r)
    def test_tie_earliest(self):
        r=example();r['curve']=[[int(s),1.] for s in p.STEPS];r['metrics']['fine']['best_step']=5
        _,q=p.inspect_curve(r);self.assertEqual(q['fine']['best_step'],5);self.assertTrue(q['coarse']['first_checkpoint'])
    def test_late_boundary(self):
        r=example();r['curve']=[[int(s),float((s-280)**2+1)] for s in p.STEPS];r['metrics']={q:dict(best_step=280,val_mse=1.) for q in ('fine','coarse')}
        _,q=p.inspect_curve(r);self.assertTrue(q['fine']['late_checkpoint']);self.assertFalse(q['fine']['final_checkpoint'])
    def test_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):p.run(Path(tmp)/'input',Path(tmp))
    def test_source_nested_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):p.run(Path(tmp),Path(tmp)/'new')

if __name__=='__main__':unittest.main()
