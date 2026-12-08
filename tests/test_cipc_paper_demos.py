import sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cipc_run_paper_demos import sphere,basin,angle,obstacle_target,prepare
from cipc_pd import load_hierarchy


class PaperDemoTests(unittest.TestCase):
    def test_rotation_preserves_geometry_and_halves_speed(self):
        x,f=sphere();edges=f[:,[0,1]];length=np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=1)
        for t in np.linspace(0,5,41):
            y=obstacle_target(x,'spin',t)
            np.testing.assert_allclose(np.linalg.norm(y[edges[:,0]]-y[edges[:,1]],axis=1),length,atol=1e-14)
            np.testing.assert_array_equal(y[:,2],x[:,2])
        eps=1e-5
        speed=lambda t:(angle(t+eps)-angle(t-eps))/(2*eps)
        self.assertAlmostEqual(speed(2),4,places=8);self.assertAlmostEqual(speed(4.5),2,places=8)
        for t in (.8,1.6,3.2,4.):self.assertLess(abs(speed(t-eps)-speed(t+eps)),1e-7)

    def test_collision_meshes_are_closed_and_nonintersecting(self):
        import ipctk
        for build in (sphere,basin):
            x,f=build();edges,count=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
            self.assertTrue(np.all(count==2))
            tri=x[f];self.assertGreater(np.min(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)),1e-9)
            self.assertFalse(ipctk.has_intersections(ipctk.CollisionMesh(x,edges.astype(np.int32),f.astype(np.int32)),x))

    def test_both_hierarchies_share_affine_rest(self):
        with tempfile.TemporaryDirectory() as temp:
            for scene in ('spin','basin'):
                path=Path(temp)/scene;prepare(path,8,scene);h=load_hierarchy(path,3)
                for k in range(3):
                    self.assertTrue(h.to_finest[k].zero_offset)
                    np.testing.assert_allclose(h.to_finest[k].position(h.rests[k]),h.rests[-1],atol=1e-13)

    def test_small_ball_large_cloth_and_horizontal_rotation(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'assets';prepare(path,16,'spin',1.4,.16,.8)
            h=load_hierarchy(path,3)
            with np.load(path/'obstacle.npz') as ob:x=ob['vertices']
            center=np.array([0,0,.8])
            np.testing.assert_allclose(np.linalg.norm(x-center,axis=1),.16,atol=1e-14)
            self.assertAlmostEqual(np.ptp(h.rests[0][:,0]),1.4)
            self.assertGreater(h.rests[0][:,2].min()-x[:,2].max(),.05)
            for axis in ('z','y'):
                y=obstacle_target(x,'spin',2,6,axis,.8)
                np.testing.assert_allclose(np.linalg.norm(y-center,axis=1),.16,atol=1e-14)
                np.testing.assert_allclose(y.mean(0),center,atol=1e-14)
            for k in range(3):self.assertTrue(h.to_finest[k].zero_offset)


if __name__=='__main__':unittest.main()
