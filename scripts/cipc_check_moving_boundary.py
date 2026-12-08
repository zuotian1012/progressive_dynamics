"""Verify C-IPC target loading does not teleport state and advances only DBC nodes."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
from cipc_run_pd import load_native,make_scene,obj


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    p.add_argument('--pd-preview',action='store_true');a=p.parse_args()
    a.source=a.source.resolve();a.build=a.build.resolve()
    root=a.output.resolve()
    if root.exists() and any(root.iterdir()):raise FileExistsError(root)
    root.mkdir(parents=True);os.chdir(root);(root/'output').mkdir();sys.argv=['cipc_moving_probe']
    J,Drivers=load_native(a.source,a.build)
    args=argparse.Namespace(pin_left=False,no_contact=True,gravity=0.,dt=.01,tolerance=1e-4,friction=0.,
        density=200.,young=30000.,poisson=.3,thickness=.0002,strain_limit=1.1,strain_activation=1.05,contact_distance=.0015)
    rest=np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]]);faces=np.array([[0,1,2]])
    obstacle=rest-[0,0,1.]
    obj(root/'cloth.obj',rest,faces);obj(root/'obstacle.obj',obstacle,faces)
    sim=make_scene(J,Drivers,root/'raw',root/'cloth.obj',root/'obstacle.obj',args)
    hook=None
    if a.pd_preview:
        fine=make_scene(J,Drivers,root/'proxy',root/'cloth.obj',None,args,proxy=True)
        hook=J.PDHook(sim.X,len(rest),lambda x,h,order,spd:J.pd_shell(fine,x,h,order,spd),100)
        hook.configure_preview(1,3,1e-8);hook.set_prediction(rest)
    sim.MDBC_tmax=-1;before=J.pd_positions(sim.X).copy();target=obstacle+[.01,0,0]
    obj(root/'target.obj',target,faces);J.FEM.Load_Dirichlet(str(root/'target.obj'),3,J.Vector3d(0,0,0),sim.DBC)
    np.testing.assert_array_equal(J.pd_positions(sim.X),before)
    sim.advance_one_time_step(.01);after=J.pd_positions(sim.X)
    np.testing.assert_allclose(after[:3],rest,rtol=0,atol=1e-12)
    np.testing.assert_allclose(after[3:],target,rtol=0,atol=1e-12)
    audit=dict(passed=True,target_shift_m=.01,state_unchanged_until_native_advance=True,pd_preview=a.pd_preview,
        cloth_max_displacement=float(np.max(np.abs(after[:3]-rest))),boundary_error=float(np.max(np.abs(after[3:]-target))))
    (root/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit))
    del hook


if __name__=='__main__':main()
