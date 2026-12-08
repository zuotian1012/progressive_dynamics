import sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cipc_run_curtain import prepare,target,width_scale
from cipc_pd import load_hierarchy

class CurtainTests(unittest.TestCase):
    def test_target_cycle_returns_and_holds(self):
        rest=np.array([[-.6,0,1.05],[0,0,1.05],[.6,0,1.05]])
        np.testing.assert_allclose(target(rest,4),rest)
        np.testing.assert_allclose(target(rest,2)[:,0],[-.6,-.27,.06])
        np.testing.assert_array_equal(target(rest,1.6),target(rest,2.2))
        scales=[width_scale(t) for t in np.linspace(0,4,401)]
        self.assertGreaterEqual(min(scales),.55);self.assertLessEqual(max(scales),1.)
        for t in (.4,1.6,2.2,3.6):
            self.assertLess(abs(width_scale(t+1e-5)-width_scale(t-1e-5))/2e-5,1e-7)

    def test_hierarchy_shares_same_five_hangers_and_affine_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'assets';prepare(path,8);h=load_hierarchy(path,3)
            pins=[]
            for k in range(3):
                with np.load(path/f'mesh_{k}.npz') as mesh:
                    ids=mesh['pins'];pins.append(mesh['vertices'][ids])
                self.assertEqual(len(np.unique(ids)),5)
                np.testing.assert_allclose(h.to_finest[k].position(h.rests[k]),h.rests[-1],atol=1e-13)
                self.assertTrue(h.to_finest[k].zero_offset)
            for x in pins[1:]:np.testing.assert_array_equal(x,pins[0])

if __name__=='__main__':unittest.main()
