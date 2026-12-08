import unittest
import numpy as np
from scipy.sparse import csr_matrix
from types import SimpleNamespace
from scripts.cipc_shirt_parent import velpro_prediction
from progressive.integrators import predict


class ShirtVelProTests(unittest.TestCase):
    def test_nonuniform_parent_velocity_and_time_index(self):
        U=csr_matrix([[1.,0.],[.25,.75],[0.,1.]])
        parent=np.array([[[0.,0.,0.],[1.,0.,0.]],[[.1,.2,-.3],[1.4,.5,-.6]],
                         [[9.,8.,7.],[6.,5.,4.]]])
        child=np.array([[2.,3.,4.],[5.,6.,7.],[8.,9.,10.]])
        expected=child+np.array([[.1,.2,-.3],[.325,.425,-.525],[.4,.5,-.6]])
        result=velpro_prediction(child,parent,U,2,.01)
        np.testing.assert_allclose(result,expected)
        reference=predict('velpro',1,1,[parent,np.stack([child-100,child])],
                          [SimpleNamespace(U=U)],.01,[np.zeros_like(parent[0]),np.zeros_like(child)])
        np.testing.assert_array_equal(result,reference)
        parent[2]=np.nan # Future parent positions must not enter the predictor.
        np.testing.assert_allclose(velpro_prediction(child,parent,U,2,.01),expected)
        np.testing.assert_array_equal(velpro_prediction(child,parent,U,1,.01),child)

    def test_invalid_time_index(self):
        for step in (0,3):
            with self.assertRaises(ValueError):velpro_prediction(np.zeros((1,3)),np.zeros((3,1,3)),csr_matrix([[1.]]),step,.01)


if __name__=='__main__':unittest.main()
