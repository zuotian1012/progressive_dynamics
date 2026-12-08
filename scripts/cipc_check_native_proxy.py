"""Numerically verify actual C-IPC shell derivatives and frozen PSQ restriction."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
from scipy.sparse import coo_matrix
from cipc_run_pd import ROOT, load_native, make_scene, obj
from cipc_pd import NativeProxy
from cloth.mesh import grid, prolongation
from progressive.prolongation import ShellProlongation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    a=p.parse_args();out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    args=argparse.Namespace(pin_left=False,no_contact=True,gravity=0.,dt=.01,tolerance=1e-4,
        friction=0.,density=200.,young=30000.,poisson=.3,thickness=.00007,
        strain_limit=1.068,strain_activation=1.034,contact_distance=.001)
    J,Drivers=load_native(a.source,a.build)
    sys.argv=['cipc_native_derivative_check'];os.chdir(out);(out/'output').mkdir()
    coarse,fine=grid(2),grid(4)
    x=coarse.rest*.1;y=fine.rest*.1
    y[:,2]+=.001*np.sin(np.pi*fine.uv[:,0])*np.sin(np.pi*fine.uv[:,1])
    path=out/'fine.obj';obj(path,y,fine.faces)
    sim=make_scene(J,Drivers,out/'native',path,None,args,proxy=True)
    transfer=ShellProlongation(x,y,coarse.faces,prolongation(coarse,fine))
    proxy=NativeProxy(transfer,lambda v,h,k,s:J.pd_shell(sim,v,h,k,s))
    rng=np.random.default_rng(17)
    x=x+2e-4*rng.normal(size=x.shape);d=rng.normal(size=x.shape);d/=np.linalg.norm(d)
    h=.01;eps=1e-6;offset=transfer.offset(x)
    def frozen(v,k):return J.pd_shell(sim,np.ascontiguousarray(transfer.U@v+offset),h,k,False)
    g=proxy(x,h,1,False)
    numerical_energy=(frozen(x+eps*d,0)-frozen(x-eps*d,0))/(2*eps)
    analytical_energy=float(np.sum(g*d))
    row,col,val=proxy(x,h,2,False)
    H=coo_matrix((val,(row,col)),shape=(x.size,x.size)).tocsr()
    numerical_h=(transfer.U.T@(frozen(x+eps*d,1)-frozen(x-eps*d,1))/(2*eps)).ravel()
    exact_h=H@d.ravel()
    gradient_error=abs(numerical_energy-analytical_energy)/max(abs(analytical_energy),1e-12)
    hessian_error=np.linalg.norm(numerical_h-exact_h)/max(np.linalg.norm(exact_h),1e-12)
    row,col,val=proxy(x,h,2,True);spd=coo_matrix((val,(row,col)),shape=(x.size,x.size)).toarray()
    min_eigen=float(np.linalg.eigvalsh((spd+spd.T)*.5).min())
    audit=dict(scope='Proxy derivative diagnostic only; restricted fine Hessian is NOT the v2 solver matrix',
               gradient_relative_error=float(gradient_error),hessian_relative_error=float(hessian_error),
               projected_min_eigenvalue=min_eigen,nonzero_offset=not transfer.zero_offset,
               passed=bool(gradient_error<1e-4 and hessian_error<1e-4 and min_eigen>-1e-10))
    (out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
    if not audit['passed']:raise SystemExit(1)


if __name__=='__main__':main()
