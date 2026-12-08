"""Check actual native Newton directions against current-level M + h² H.

The projected finest Hessian is evaluated only as a negative control, never
provided to the solver. Contact/strain are disabled to isolate elastic assembly.
"""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
from scipy.sparse import coo_matrix
from cipc_run_pd import load_native, make_scene, obj
from cipc_pd import NativeProxy
from cloth.mesh import grid, prolongation
from progressive.prolongation import ShellProlongation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    args=argparse.Namespace(pin_left=False,no_contact=True,gravity=0.,dt=.01,tolerance=1e-3,
        friction=0.,density=200.,young=30000.,poisson=.3,thickness=.001,
        strain_limit=1.068,strain_activation=1.034,contact_distance=.001)
    J,D=load_native(a.source,a.build)
    sys.argv=['hessian_direction_check'];os.chdir(out);(out/'output').mkdir()
    c,f=grid(2),grid(4);x=c.rest*.1;y=f.rest*.1
    x[:,2]+=.003*np.sin(np.pi*c.uv[:,0])*np.sin(np.pi*c.uv[:,1])
    y[:,2]+=.004*np.sin(np.pi*f.uv[:,0])*np.sin(np.pi*f.uv[:,1])
    obj(out/'coarse.obj',x,c.faces);obj(out/'fine.obj',y,f.faces)
    sim=make_scene(J,D,out/'solve',out/'coarse.obj',None,args)
    ref=make_scene(J,D,out/'reference',out/'coarse.obj',None,args,proxy=True)
    fine=make_scene(J,D,out/'fine',out/'fine.obj',None,args,proxy=True)
    sim.kappa_s=J.Vector2d(0,0)
    # Amplify bending so accidentally disabling the coarse bending branch fails.
    sim.bendingStiffMult=ref.bendingStiffMult=fine.bendingStiffMult=100.
    tr=ShellProlongation(x,y,c.faces,prolongation(c,f))
    proxy=NativeProxy(tr,lambda v,h,k,s:J.pd_shell(fine,v,h,k,s))
    calls=[];checks=[];mass=sim.massMatrix.Get_Matrix().tocsr()
    def evaluate(v,h,k,s):
        calls.append(k)
        if k==2:raise AssertionError('Solver requested a finest proxy Hessian')
        return proxy(v,h,k,s)
    def matrix(entries):
        r,c,v=entries
        return coo_matrix((v,(r,c)),shape=(x.size,x.size)).tocsr()
    def diagnostic(event,*data):
        if event!='direction':return
        state,d,g,iteration,gd,native_residual=data
        if gd:raise AssertionError('Expected native Newton direction')
        H=matrix(J.pd_shell(ref,state,args.dt,2,True))
        old=matrix(proxy(state,args.dt,2,True))
        ref.bendingStiffMult=0.
        membrane=matrix(J.pd_shell(ref,state,args.dt,2,True))
        ref.bendingStiffMult=100.
        d=np.asarray(d).ravel();g=np.asarray(g).ravel();scale=max(np.linalg.norm(g),1e-20)
        error=float(np.linalg.norm((mass+H)@d+g)/scale)
        old_error=float(np.linalg.norm((mass+old)@d+g)/scale)
        no_bending=float(np.linalg.norm((mass+membrane)@d+g)/scale)
        checks.append(dict(iteration=int(iteration),current_relative_residual=error,
            restricted_fine_relative_residual=old_error,missing_bending_relative_residual=no_bending))
        if error>1e-7:raise AssertionError(checks[-1])
    hook=J.PDHook(sim.X,len(x),evaluate,1000);hook.set_diagnostic(diagnostic)
    prediction=x+np.random.default_rng(82).normal(size=x.shape)*1e-5
    hook.set_prediction(prediction);sim.advance_one_time_step(args.dt)
    audit=dict(passed=bool(checks and max(q['restricted_fine_relative_residual'] for q in checks)>1e-4
        and max(q['missing_bending_relative_residual'] for q in checks)>1e-4 and 2 not in calls),
        actual_native_directions=checks,proxy_derivative_orders=sorted(set(calls)),
        nonzero_offset=not tr.zero_offset,binary=str(J.__file__))
    (out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
    if not audit['passed']:raise SystemExit(1)


if __name__=='__main__':main()
