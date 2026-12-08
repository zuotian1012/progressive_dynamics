import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cipc_run_ring import prepare,target,torus
from cipc_pd import load_hierarchy


class RingTests(unittest.TestCase):
    def test_torus_closed_outward_and_clear_grip(self):
        x,f=torus(.12)
        directed=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        edges,count=np.unique(np.sort(directed,axis=1),axis=0,return_counts=True)
        self.assertTrue(np.all(count==2))
        self.assertEqual(len(x)-len(edges)+len(f),0)
        tri=x[f];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        center=tri.mean(1);radial=center[:,:2]/np.linalg.norm(center[:,:2],axis=1)[:,None]
        outward=center-np.column_stack((.135*radial,np.zeros(len(center))))
        self.assertTrue(np.all(np.einsum('ij,ij->i',normal,outward)>0))
        self.assertGreater(.07-np.sqrt(2)*.0375,.001+.00008)

    def test_hierarchy_and_same_physical_grip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'assets';prepare(path,16,.12);h=load_hierarchy(path,3)
            for k,expected in enumerate((9,25,81)):
                with np.load(path/f'mesh_{k}.npz') as mesh:
                    grip=mesh['vertices'][mesh['pins']]
                self.assertEqual(len(grip),expected)
                np.testing.assert_allclose(grip[:,:2].min(0),[-.0375,-.0375])
                np.testing.assert_allclose(grip[:,:2].max(0),[.0375,.0375])
                np.testing.assert_allclose(h.to_finest[k].position(h.rests[k]),h.rests[-1],atol=1e-12)
                self.assertTrue(h.to_finest[k].zero_offset)

    def test_motion_ends_and_preserves_grip_shape(self):
        rest=np.array([[-.0375,-.0375,.3],[.0375,.0375,.3]])
        np.testing.assert_array_equal(target(rest,0),rest)
        np.testing.assert_allclose(target(rest,5)[:,2],-.55)
        np.testing.assert_array_equal(target(rest,5),target(rest,6))
        for t in np.linspace(0,6,31):
            np.testing.assert_array_equal(target(rest,t)[:,:2],rest[:,:2])
            np.testing.assert_allclose(np.diff(target(rest,t),axis=0),np.diff(rest,axis=0))

    def test_small_ring_requires_reduced_grip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'assets'
            with self.assertRaises(ValueError):prepare(path,16,.025)
            self.assertFalse(path.exists())
            prepare(path,16,.025,grip_width=0.)
            for k in range(3):
                with np.load(path/f'mesh_{k}.npz') as mesh:
                    self.assertEqual(len(mesh['pins']),1)
                    np.testing.assert_allclose(mesh['vertices'][mesh['pins']],[[0,0,.3]])
            with np.load(path/'obstacle.npz') as ob:
                self.assertAlmostEqual(np.linalg.norm(ob['vertices'][:,:2],axis=1).min(),.025)

    def test_close_gap_larger_mesh_and_short_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'assets'
            prepare(path,32,.025,grip_width=0.,initial_height=.065,travel=.615)
            with np.load(path/'mesh_0.npz') as mesh, np.load(path/'obstacle.npz') as ob:
                rest=mesh['vertices'];pins=mesh['pins']
                self.assertEqual(len(rest),1089)
                self.assertEqual(len(mesh['faces']),2048)
                self.assertEqual(len(pins),1)
                self.assertAlmostEqual(rest[:,2].min()-ob['vertices'][:,2].max(),.05)
                np.testing.assert_allclose(target(rest,2.,2.,.615)[pins,2],-.55)
                np.testing.assert_array_equal(target(rest,2.,2.,.615),target(rest,2.5,2.,.615))
            h=load_hierarchy(path,3)
            self.assertEqual([len(x) for x in h.rests],[1089,4225,16641])
            np.testing.assert_allclose(h.to_finest[0].position(h.rests[0]),h.rests[-1],atol=1e-12)


if __name__=='__main__':unittest.main()
