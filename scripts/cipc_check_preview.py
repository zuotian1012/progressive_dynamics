"""Native regression: coarse tiny-search exit restores X and finalizes velocity."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
from cipc_run_pd import load_native,make_scene,obj
from cloth.mesh import grid


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True)
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    os.chdir(out);(out/'output').mkdir();sys.argv=['preview_regression']
    m=grid(2);x=m.rest.copy();obj(out/'cloth.obj',x,m.faces)
    args=argparse.Namespace(pin_left=False,no_contact=True,gravity=0.,dt=.01,tolerance=.001,friction=0.,
        density=200.,young=30000.,poisson=.3,thickness=.0002,strain_limit=1.1,strain_activation=1.05,contact_distance=.0015)
    sim=make_scene(J,D,out/'raw',out/'cloth.obj',None,args)
    force=[True]
    def intentionally_inconsistent(y,h,order,spd):
        if order==0:return h*h*(1+np.sum(y[:,2])) if force[0] else 0.
        if order==1:
            g=np.zeros_like(y)
            if force[0]:g[:,2]=-h*h
            return g
        return np.array([],dtype=np.int32),np.array([],dtype=np.int32),np.array([],dtype=float)
    hook=J.PDHook(sim.X,len(x),intentionally_inconsistent,30)
    finest_rejected=False
    try:hook.configure_preview(1,1,1e-8)
    except RuntimeError:finest_rejected=True
    assert finest_rejected
    hook.configure_preview(0,1,1e-8);hook.set_prediction(x)
    sim.advance_one_time_step(.01);info=hook.preview_info()
    assert info['stopped'] and info['direction_rms']>args.tolerance
    assert np.array_equal(J.pd_positions(sim.X),x)
    assert np.count_nonzero(J.pd_velocity(sim.nodeAttr))==0
    force[0]=False;hook.set_prediction(x);assert not hook.preview_info()['stopped']
    sim.advance_one_time_step(.01);assert not hook.preview_info()['stopped']
    force[0]=True;hook.configure_preview(0,1,0.);hook.set_prediction(x)
    exhausted=False
    try:sim.advance_one_time_step(.01)
    except RuntimeError as exc:exhausted='budget exhausted' in str(exc)
    assert exhausted and not hook.preview_info()['stopped']
    result=dict(passed=True,preview=info,restored_bitwise=True,velocity_zero=True,
        per_step_status_reset=True,finest_preview_rejected=True,budget_exhaustion_not_accepted=True)
    (out/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
