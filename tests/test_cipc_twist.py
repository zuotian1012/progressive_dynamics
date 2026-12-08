"""Regression checks for rectangular hierarchy and prescribed twisting grips."""
import sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cipc_run_twist import prepare,target,angle,initial_position
from cipc_pd import load_hierarchy

class TwistTests(unittest.TestCase):
    def test_nonnested_rectangular_proxy_and_grips(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'assets';prepare(p);h=load_hierarchy(p,3)
            self.assertEqual([len(x) for x in h.rests],[4131,10285,18193])
            self.assertEqual([len(f) for f in h.faces],[8000,20160,35840])
            for k,x in enumerate(h.rests):
                np.testing.assert_allclose(np.ptp(x,axis=0),[1,.7,0],atol=1e-13)
                np.testing.assert_allclose(h.to_finest[k].position(x),h.rests[-1],atol=1e-13)
                for sign in (-1,1):
                    ids=np.flatnonzero(sign*x[:,0]>=.475-1e-10)
                    ref=np.linalg.norm(x[ids]-x[ids[0]],axis=1)
                    np.testing.assert_array_equal(initial_position(x)[ids],x[ids])
                    for t in np.linspace(0,12,25):
                        q=target(x,t)
                        np.testing.assert_allclose(np.linalg.norm(q[ids]-q[ids[0]],axis=1),ref,atol=1e-13)
                q=target(x,12);np.testing.assert_allclose(q[:,1:],x[:,1:],atol=1e-13)
    def test_affine_and_grip_transfer_and_fixed_finest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'new';old=Path(d)/'old';prepare(p);prepare(old,40)
            h=load_hierarchy(p,3)
            with np.load(old/'mesh_2.npz') as mesh:
                np.testing.assert_array_equal(h.rests[2],mesh['vertices'])
                np.testing.assert_array_equal(h.faces[2],mesh['faces'])
            A=np.array([[1.1,.2,.3],[.1,.9,.2],[-.2,.1,1.]])
            for k in range(3):
                self.assertTrue(h.to_finest[k].zero_offset)
                np.testing.assert_allclose(h.to_finest[k].position(h.rests[k]@A+[.2,.4,.1]),h.rests[-1]@A+[.2,.4,.1],atol=1e-12)
            for k in range(2):
                pins=np.flatnonzero(abs(h.rests[k+1][:,0])>=.475-1e-10)
                for t in [0,.5,2,3,4,5,8,10,12]:
                    np.testing.assert_allclose(h.adjacent[k].position(target(h.rests[k],t))[pins],target(h.rests[k+1],t)[pins],atol=1e-12)

    def test_original_width_remains_available(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'assets';prepare(p,40,width=.3);h=load_hierarchy(p,3)
            self.assertEqual([len(x) for x in h.rests],[533,2025,7889])
            for k,x in enumerate(h.rests):
                np.testing.assert_allclose(h.to_finest[k].position(x),h.rests[-1],atol=1e-13)

    def test_unwrapped_angle_and_smooth_transitions(self):
        self.assertAlmostEqual(angle(5),4*np.pi)
        self.assertAlmostEqual(angle(3),2*np.pi)
        self.assertEqual(angle(11),0)
        for t in [1,5,7,11]:
            self.assertLess(abs(angle(t+1e-5)-angle(t-1e-5))/2e-5,1e-7)

if __name__=='__main__':unittest.main()
