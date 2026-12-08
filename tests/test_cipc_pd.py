import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy.sparse import coo_matrix, eye
from cloth.mesh import grid, prolongation
from progressive.prolongation import ShellProlongation
from progressive.integrators import predict
from scripts.cipc_pd import NativeProxy, residual_diagnostics


class CIPCProxyTests(unittest.TestCase):
    def test_prepared_solver_preserves_entire_native_hessian_assembly(self):
        from scripts.cipc_prepare_pd import ROOT, prepare
        name='Library/FEM/Shell/INC_POTENTIAL.h'
        marker='void Compute_IncPotential_Hessian('
        with tempfile.TemporaryDirectory() as tmp:
            destination=Path(tmp)/'source'
            manifest=prepare(destination)
            original=(ROOT/'external/Codim-IPC-main'/name).read_text()
            derived=(destination/name).read_text()
            self.assertEqual(original[original.index(marker):],derived[derived.index(marker):])
            self.assertNotIn('PD_Hessian(',derived)
            self.assertEqual(derived.count('bendingStiffMult && !PD_Has(X)'),2)
            self.assertEqual(manifest['elastic_hessian'],'current_level_native_projected')

    def transfer(self, offset=False):
        a,b=grid(2),grid(4)
        x,y=a.rest.copy(),b.rest.copy()
        if offset:
            y[:,2]=.01*np.sin(np.pi*b.uv[:,0])*np.sin(np.pi*b.uv[:,1])
        return ShellProlongation(x,y,a.faces,prolongation(a,b))

    def quadratic(self,y,h,order,spd):
        if order==0:return h*h*.5*np.sum(y*y)
        if order==1:return h*h*y
        i=np.arange(y.size);return i,i,np.full(y.size,h*h)

    def test_restricted_gradient_and_hessian_against_finite_difference(self):
        p=self.transfer();f=NativeProxy(p,self.quadratic)
        rng=np.random.default_rng(9);x=p.coarse_rest+.01*rng.normal(size=p.coarse_rest.shape)
        d=rng.normal(size=x.shape);e=1e-6;h=.02
        g=f(x,h,1,True)
        numeric=(f(x+e*d,h,0,True)-f(x-e*d,h,0,True))/(2*e)
        self.assertAlmostEqual(numeric,np.sum(g*d),places=10)
        row,col,v=f(x,h,2,True);H=coo_matrix((v,(row,col)),shape=(x.size,x.size))
        np.testing.assert_allclose(H@d.ravel(),((f(x+e*d,h,1,True)-f(x-e*d,h,1,True))/(2*e)).ravel(),atol=1e-12)

    def test_nonzero_offset_uses_frozen_derivative_and_full_trial_energy(self):
        p=self.transfer(True);f=NativeProxy(p,self.quadratic);x=p.coarse_rest.copy();h=.03
        self.assertFalse(p.zero_offset)
        np.testing.assert_allclose(f(x,h,1,True),h*h*(p.U.T@p.position(x)))
        x[:,2]+=.1*x[:,0]**2
        self.assertAlmostEqual(f(x,h,0,True),self.quadratic(p.position(x),h,0,True))

    def test_three_level_uniform_translation_predictors(self):
        p=self.transfer();q=ShellProlongation(p.fine_rest,p.fine_rest,grid(4).faces,eye(len(p.fine_rest)))
        rests=[p.coarse_rest,p.fine_rest,p.fine_rest]
        velocity=np.array([.2,-.1,.3]);h=.02
        tracks=[np.stack([x,x+h*velocity]) for x in rests]
        velocities=[np.broadcast_to(velocity,x.shape) for x in rests]
        for method in ('semi','full','velpro'):
            for k in range(3):
                np.testing.assert_allclose(predict(method,k,1,tracks,[p,q],h,velocities),rests[k]+2*h*velocity,atol=1e-14)

    def test_actual_history_is_diagnostic_not_an_extra_stopping_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'residual.txt'
            # Actual history from the previously rejected native shirt step 9.
            path.write_text('1 .001811411\n2 .0004553038\n3 .0004553038\n')
            diagnostic=residual_diagnostics(path,0,.001)
            self.assertFalse(diagnostic['three_actual_residuals_below_tolerance'])
            self.assertLess(diagnostic['final_actual_residual'],.001)
            path.write_text('1 0\n2 0\n3 nan\n')
            diagnostic=residual_diagnostics(path,0,.001)
            self.assertIsNone(diagnostic['final_actual_residual'])
            self.assertFalse(diagnostic['three_actual_residuals_below_tolerance'])


if __name__=='__main__':unittest.main()
