import unittest
import numpy as np
from scripts import asoc_phase26c_weather_forecast as m

class Tests(unittest.TestCase):
    def test_jobs(self):
        j=m.jobs();self.assertEqual(len(j),16);self.assertEqual(len(set(j)),16)
        for r in m.BOUNDS:
            self.assertEqual(sum(k[0]==r for k in j),8)
    def test_grid(self):
        self.assertEqual(m.STEPS%m.COARSE,0);self.assertEqual(m.COARSE%m.FINE,0)
    def test_checkpoint(self):
        c=[[1,3.],[2,1.],[3,1.],[4,2.]];metrics={p:dict(best_step=2,val_mse=1.,test_mse=2.,test_mae=1.) for p in m.POLICIES}
        m.validate_curve(c,metrics,4,1,2)
        metrics['fine']['best_step']=3
        with self.assertRaises(ValueError):m.validate_curve(c,metrics,4,1,2)
    def test_curve_invalid(self):
        with self.assertRaises(ValueError):m.validate_curve([[1,float('nan')]],{},1,1,1)
    def test_fp(self):
        self.assertEqual(m.fp({'b':1,'a':2}),m.fp({'a':2,'b':1}))
        self.assertNotEqual(m.fp({'a':1}),m.fp({'a':2}))
