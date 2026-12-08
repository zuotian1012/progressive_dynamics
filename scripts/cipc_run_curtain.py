"""Three-level native C-IPC curtain with five moving Dirichlet hangers."""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
from cipc_run_pd import ROOT,load_native,make_scene,obj
from atomic_json import write_json

def smooth(t):
    t=max(0.,min(1.,t));return t*t*t*(10+t*(-15+6*t))

def width_scale(t):
    if t<.4:return 1.
    if t<1.6:return 1-.45*smooth((t-.4)/1.2)
    if t<2.2:return .55
    if t<3.6:return .55+.45*smooth((t-2.2)/1.4)
    return 1.

def target(rest,t):
    x=rest.copy();x[:,0]=-.6+(rest[:,0]+.6)*width_scale(t)
    return x

def prepare(out,base):
    import numpy as np
    from scipy.sparse import save_npz
    from cloth.mesh import grid,prolongation
    out.mkdir();meshes=[grid(base*2**k) for k in range(3)]
    for k,m in enumerate(meshes):
        u,v=m.uv.T
        x=np.column_stack((1.2*u-.6,.02*(1-v),.25+.8*v))
        pins=np.array([np.argmin((u-q)**2+(v-1)**2) for q in np.linspace(0,1,5)])
        np.savez(out/f'mesh_{k}.npz',vertices=x,faces=m.faces,pins=pins)
        if k:save_npz(out/f'map_{k-1}_{k}.npz',prolongation(meshes[k-1],m))
    write_json(out/'scene.json',dict(scene='curtain',width=1.2,height=.8,hangers=5,
        initial_bottom_forward_offset=.02,minimum_width_scale=.55,
        hierarchy='Nested planar rest hierarchy: PSQ rest offsets are zero. This scene demonstrates PD refinement, not nonzero-offset PSQ.',
        phases=[[0,.4,'hang'],[.4,1.6,'gather'],[1.6,2.2,'hold'],[2.2,3.6,'open'],[3.6,4,'release_motion']],
        boundary='Five moving cloth Dirichlet points, not frictional grasp. Rail is visualization only.'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--base',type=int,default=8)
    p.add_argument('--steps',type=int,default=200);p.add_argument('--dt',type=float,default=.02)
    p.add_argument('--start-level',type=int,default=0);p.add_argument('--max-level',type=int,default=2)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--max-newton',type=int,default=1500)
    p.add_argument('--tolerance',type=float,default=1e-4);p.add_argument('--method',choices=['semi','full','velpro'],default='semi')
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    a=p.parse_args()
    if not 0<=a.start_level<=a.max_level<=2 or a.base%4 or a.base<4 or a.dt<=0 or a.steps<1:p.error('Invalid levels, base, steps or dt')
    os.environ.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false')
    import numpy as np
    from cipc_pd import NativeProxy,load_hierarchy,residual_diagnostics
    from progressive.integrators import predict
    out=a.output.resolve();assets=out/'assets'
    args=argparse.Namespace(pin_left=False,no_contact=False,gravity=9.81,dt=a.dt,tolerance=a.tolerance,
        friction=.3,density=200.,young=30000.,poisson=.3,thickness=.0002,
        strain_limit=1.1,strain_activation=1.05,contact_distance=.001)
    J,D=load_native(a.source,a.build)
    params={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('start_level','max_level','output')}
    if a.start_level==0:
        out.mkdir(parents=True,exist_ok=False);prepare(assets,a.base)
        m=dict(scene='curtain',completed=False,status='initializing',parameters=params,material=vars(args),
            elastic_hessian='current_level_native_projected',levels=[],binary_sha256=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest(),
            sources_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/integrators.py']})
    else:
        m=json.loads((out/'run.json').read_text())
        if m['parameters']!=params or m['binary_sha256']!=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest():raise ValueError('Parent parameters/binary changed')
        for f,h in m['sources_sha256'].items():
            if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError('Source changed since coarse run')
        if len(m['levels'])!=a.start_level or not all(r['completed'] for r in m['levels']):raise ValueError('Invalid parent completion')
    h=load_hierarchy(assets,3);sys.argv=['curtain'];os.chdir(out);(out/'output').mkdir(exist_ok=True)
    paths=[]
    for k in range(3):
        path=assets/f'cloth_{k}.obj';obj(path,h.rests[k],h.faces[k]);paths.append(path)
    fine=make_scene(J,D,out/'proxy',paths[2],None,args,proxy=True)
    tracks=[np.load(out/f'L{k}/positions.npy',mmap_mode='r') for k in range(a.start_level)]
    initials=[np.zeros_like(x) for x in h.rests];start=time.perf_counter();hook=None
    try:
        for k in range(a.start_level,a.max_level+1):
            root=out/f'L{k}';root.mkdir();rest=h.rests[k];faces=h.faces[k];pins=np.load(assets/f'mesh_{k}.npz')['pins']
            sim=make_scene(J,D,root/'raw',paths[k],None,args)
            z=J.Vector3d(0,0,0);axis=J.Vector3d(1,0,0)
            for q in np.linspace(0,1,5):
                sim.set_DBC(J.Vector3d(float(q-.0001),-1,.9999),J.Vector3d(float(q+.0001),2,1.0001),z,z,axis,0)
            # V4dStorage has no Python size accessor. Verify selection windows
            # against the same normalized bounding-box rule as Init_Dirichlet.
            uvw=(rest-rest.min(0))/np.maximum(np.ptp(rest,axis=0),1e-30)
            selected=np.flatnonzero((uvw[:,2]>=.9999)&np.any(np.abs(uvw[:,0,None]-np.linspace(0,1,5))<=.0001,axis=1))
            if not np.array_equal(selected,pins):raise RuntimeError('Hanger selection mismatch')
            sim.MDBC_tmax=-1
            proxy=NativeProxy(h.to_finest[k],lambda x,dt,o,spd:J.pd_shell(fine,x,dt,o,spd))
            hook=J.PDHook(sim.X,len(rest),proxy,a.max_newton)
            x=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,len(rest),3))
            x[:]=np.nan;x[0]=rest;x.flush();tracks.append(x)
            r=dict(level=k,vertices=len(rest),completed=False,completed_steps=0,steps=[],pins=pins.tolist())
            m['levels'].append(r);m['status']='running';write_json(out/'run.json',m)
            sim.write(0)
            for step in range(1,a.steps+1):
                if (out/'STOP').exists():raise InterruptedError('STOP requested')
                wanted=target(rest,step*a.dt);obj(root/'target.obj',wanted,faces)
                before_x=np.asarray(J.pd_positions(sim.X)).copy()
                J.FEM.Load_Dirichlet(str(root/'target.obj'),0,z,sim.DBC)
                if not np.array_equal(before_x,J.pd_positions(sim.X)):raise RuntimeError('Target loading teleported cloth')
                hook.set_prediction(predict(a.method,k,step-1,tracks,h.adjacent,a.dt,initials))
                residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
                before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(a.dt)
                pos=np.asarray(J.pd_positions(sim.X));err=float(np.max(np.abs(pos[pins]-wanted[pins])))
                # Moving native DBCs use a penalty solve; quantify their finite
                # tracking error instead of requiring bitwise fixed targets.
                if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or err>1e-5:raise RuntimeError(f'Invalid native step; boundary error {err}')
                x[step]=pos;x.flush();sim.write(step)
                r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                    boundary_error=err,converged=True,preview_stop=False,**residual_diagnostics(residual,offset,a.tolerance)))
                r['completed_steps']=step;r['proxy_evaluations']=proxy.calls
                m['last_invocation_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)
                if step%10==0:print(f'CURTAIN L{k} {step}/{a.steps}',flush=True)
            r['completed']=True
            r['positions_sha256']=hashlib.sha256((root/'positions.npy').read_bytes()).hexdigest()
            del hook;hook=None
        m.update(completed=a.max_level==2,status='completed' if a.max_level==2 else 'coarse_ready')
    except BaseException as e:m.update(status='failed',error=repr(e));raise
    finally:write_json(out/'run.json',m)

if __name__=='__main__':main()
