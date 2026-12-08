"""Replay one difficult saved state with exact moving DBC; diagnostic only."""
import argparse,json,os,sys,time
from pathlib import Path
from cipc_run_pd import load_native,make_scene,obj
from cipc_pd import load_hierarchy,NativeProxy,residual_diagnostics
from cipc_run_twist import target
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--parent',type=Path,default=Path('output/cipc_twist_wide_4k_tol1e3_6s_20261205'));p.add_argument('--step',type=int,default=270);p.add_argument('--dt',type=float);p.add_argument('--strain-stiffness',type=float,default=1000);p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-exact-dbc-v2/source'));p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-exact-dbc-v2/build'));a=p.parse_args()
root=a.output.resolve();root.mkdir(parents=True,exist_ok=False)
parent=a.parent.resolve();m=json.loads((parent/'run.json').read_text());args=argparse.Namespace(**m['material']);h=load_hierarchy(parent/'assets',3)
old_dt=args.dt
if a.dt is not None:args.dt=a.dt
J,D=load_native(a.source,a.build)
sys.argv=['exact_probe'];os.chdir(root);(root/'output').mkdir()
for k in [0,2]:obj(root/f'cloth_{k}.obj',h.rests[k],h.faces[k])
fine=make_scene(J,D,root/'proxy',root/'cloth_2.obj',None,args,proxy=True)
sim=make_scene(J,D,root/'raw',root/'cloth_0.obj',None,args)
z=J.Vector3d(0,0,0);axis=J.Vector3d(1,0,0)
sim.set_DBC(J.Vector3d(-.001,-1,-1),J.Vector3d(.0250001,2,2),z,z,axis,0)
sim.set_DBC(J.Vector3d(.9749999,-1,-1),J.Vector3d(1.001,2,2),z,z,axis,0);sim.MDBC_tmax=-1
sim.kappa_s=J.Vector2d(a.strain_stiffness,0)
x=np.load(parent/'L0/positions.npy',mmap_mode='r');start=x[a.step].copy();J.pd_shell(sim,start,args.dt,0,False)
proxy=NativeProxy(h.to_finest[0],lambda y,dt,o,spd:J.pd_shell(fine,y,dt,o,spd));hook=J.PDHook(sim.X,len(start),proxy,1500)
hook.set_prediction(start+args.dt/old_dt*(start-x[a.step-1]));wanted=target(h.rests[0],m['parameters'].get('time_offset',0)+a.step*old_dt+args.dt);obj(root/'target.obj',wanted,h.faces[0]);J.FEM.Load_Dirichlet(str(root/'target.obj'),0,z,sim.DBC)
tick=time.perf_counter();sim.current_frame=a.step+1
try:
 sim.advance_one_time_step(args.dt);pos=np.asarray(J.pd_positions(sim.X));np.save(root/'result.npy',pos)
 pins=np.load(parent/'assets/mesh_0.npz')['pins'];error=float(np.max(abs(pos[pins]-wanted[pins])))
 from progressive.prolongation import frames
 tri=pos[h.faces[0]];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
 stretch=float(np.linalg.svd(ds@frames(h.rests[0],h.faces[0])[2],compute_uv=False)[:,0].max())
 result=dict(completed=True,parent=str(parent),parent_step=a.step,target_time=m['parameters'].get('time_offset',0)+a.step*old_dt+args.dt,dt=args.dt,strain_stiffness=a.strain_stiffness,boundary_error=error,maximum_stretch=stretch,seconds=time.perf_counter()-tick,**residual_diagnostics(root/'raw/residual.txt',0,args.tolerance))
 assert error<=1e-12 and stretch<args.strain_limit and not J.Get_Parameter('Terminate',False)
except BaseException as e:
 (root/'probe.json').write_text(json.dumps(dict(completed=False,error=repr(e)),indent=2));raise
(root/'probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
