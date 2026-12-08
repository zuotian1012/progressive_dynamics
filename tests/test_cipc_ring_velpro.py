import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse import eye
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cipc_run_ring_velpro import digest,verify_parent
from progressive.integrators import predict


class RingVelProTests(unittest.TestCase):
    def test_adjacent_parent_increment_keeps_fine_position_and_zero_initial_velocity(self):
        parent=np.array([[[0.,0,0]],[[1.,2,3]],[[2.,4,6]]])
        current=np.array([[[10.,0,0]],[[20.,30,40]],[[0.,0,0]]])
        p=SimpleNamespace(U=eye(1,format='csr'))
        initials=[np.zeros((1,3)),np.zeros((1,3))]
        np.testing.assert_array_equal(predict('velpro',1,0,[parent,current],[p],.01,initials),current[0])
        np.testing.assert_array_equal(predict('velpro',1,1,[parent,current],[p],.01,initials),[[21.,32,43]])

    def test_completed_parent_hash_and_state_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'assets').mkdir();(root/'L0').mkdir()
            rest=np.zeros((2,3));np.savez(root/'assets/mesh_0.npz',vertices=rest)
            np.save(root/'L0/positions.npy',np.zeros((3,2,3)))
            np.save(root/'L0/obstacle_positions.npy',np.zeros((3,1,3)))
            r=dict(level=0,completed=True,completed_steps=2,vertices=2,
                   **{name+'_sha256':digest(root/f'L0/{name}.npy') for name in ('positions','obstacle_positions')})
            m=dict(scene='ring',completed=True,levels=[r],parameters=dict(steps=2),binary_sha256='binary',
                   assets_sha256={'mesh_0.npz':digest(root/'assets/mesh_0.npz')})
            (root/'run.json').write_text(json.dumps(m))
            (root/'audit.json').write_text(json.dumps(dict(completed=True,saved_state_passed=True,ccd_limited_steps=[1])))
            _,audit=verify_parent(root,'binary')
            self.assertEqual(audit['ccd_limited_steps'],[1])
            with self.assertRaises(ValueError):verify_parent(root,'other')
            np.save(root/'L0/positions.npy',np.ones((3,2,3)))
            with self.assertRaises(ValueError):verify_parent(root)


if __name__=='__main__':unittest.main()
