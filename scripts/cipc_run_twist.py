"""Native C-IPC PD twisting cloth with a configurable width and a planar fine proxy."""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
from cipc_run_pd import ROOT,load_native,make_scene,obj
from atomic_json import write_json

def smooth(t):
    t=max(0.,min(1.,t));return t*t*t*(10+t*(-15+6*t))

def angle(t):
    if t <= 1: return 0.
    if t < 5: return 4*3.141592653589793*smooth((t-1)/4)
    if t <= 7: return 4*3.141592653589793
    if t < 11: return 4*3.141592653589793*(1-smooth((t-7)/4))
    return 0.


def target(rest,t):
    import numpy as np
    x=rest.copy();ratio=1-.2*smooth(t)
    for sign in (-1,1):
        ids=sign*rest[:,0]>=.475-1e-10
        center=np.array([sign*.4875,0,0.])
        local=rest[ids]-center
        q=sign*angle(t)/2;c,s=np.cos(q),np.sin(q)
        rot=np.array([[1,0,0],[0,c,-s],[0,s,c]])
        x[ids]=local@rot.T+center*np.array([ratio,1,1])
    return x


def rectangular_grid(nx,ny,width=.7):
    import numpy as np
    u,v=np.meshgrid(np.linspace(0,1,nx+1),np.linspace(0,1,ny+1))
    faces=[]
    for j in range(ny):
        for i in range(nx):
            a=j*(nx+1)+i;b=a+1;c=a+nx+1;d=c+1
            faces.extend(((a,b,d),(a,d,c)))
    return np.column_stack((u.ravel()-.5,width*(v.ravel()-.5),np.zeros(u.size))),np.array(faces)


def material_map(coarse_cells,fine_rest,width):
    """Barycentric transfer and material-space containing triangles."""
    import numpy as np
    from scipy.sparse import csr_matrix
    cx,cy=coarse_cells
    q=np.round(np.column_stack(((fine_rest[:,0]+.5)*cx,(fine_rest[:,1]/width+.5)*cy)),12)
    cell=np.minimum(np.floor(q).astype(int),[cx-1,cy-1])
    s,t=(q-cell).T;a=cell[:,1]*(cx+1)+cell[:,0]
    lower=s>=t
    ids=np.column_stack((a,np.where(lower,a+1,a+cx+1),a+cx+2))
    weights=np.column_stack((1-np.maximum(s,t),np.abs(s-t),np.minimum(s,t)))
    U=csr_matrix((weights.ravel(),(np.repeat(np.arange(len(q)),3),ids.ravel())),shape=(len(q),(cx+1)*(cy+1)))
    U.eliminate_zeros()
    anchors=2*(cell[:,1]*cx+cell[:,0])+(~lower).astype(int)
    return U,anchors


def prepare(out,base=None,width=.7):
    import numpy as np
    from scipy.sparse import save_npz
    if not np.isfinite(width) or width<=0:
        raise ValueError('Width must be positive and finite')
    if base is None:
        cells=[(80,round(50*width/.7)),(120,round(84*width/.7)),(160,round(112*width/.7))]
    else:
        if base<40 or base%40 or not np.isclose(base*width,round(base*width),rtol=0,atol=1e-10):
            raise ValueError('Legacy base must be a multiple of 40, with an integer number of width cells')
        cells=[(base*2**k,round(base*width)*2**k) for k in range(3)]
    if min(ny for nx,ny in cells)<2:raise ValueError('At least two width cells required')
    levels=[];rests=[]
    out.mkdir()
    for k,(nx,ny) in enumerate(cells):
        x,f=rectangular_grid(nx,ny,width);rests.append(x)
        pins=np.flatnonzero(np.abs(x[:,0])>=.475-1e-10)
        np.savez(out/f'mesh_{k}.npz',vertices=x,faces=f,pins=pins)
        levels.append(dict(level=k,cells=[nx,ny],vertices=len(x),triangles=len(f),grid_spacing_xy_m=[1/nx,width/ny],pins=len(pins)))
        if k:
            U,anchors=material_map(cells[k-1],x,width)
            save_npz(out/f'map_{k-1}_{k}.npz',U)
            np.save(out/f'anchors_{k-1}_{k}.npy',anchors)
    # Hierarchy composes adjacent U matrices. For nonnested grids their row
    # support may span multiple coarse faces. Rest offsets are zero; these
    # explicit material anchors avoid the nested-support face inference.
    for k in range(3):
        _,anchors=material_map(cells[k],rests[-1],width)
        np.save(out/f'anchors_{k}_2.npy',anchors)
    write_json(out/'scene.json',dict(scene='twist',length=1.,width=width,grip_width=.025,levels=levels,
        relative_twist_degrees=720,grip_center_distance_ratio=.8,gravity=0,friction=0,
        initial_perturbation_m=.0001,rest='planar',hierarchy=' -> '.join(str(q['vertices']) for q in levels),
        transfer='Adjacent material-space barycentric maps; composed U to finest, explicit material anchors, zero planar rest offsets. New default grids are nonnested.',
        phases=[[0,1,'shorten'],[1,5,'twist'],[5,7,'hold'],[7,11,'untwist'],[11,12,'hold']],
        boundary='Prescribed rigid motion of two cloth strips; no physical gripper geometry.'))


def initial_position(rest):
    import numpy as np
    x=rest.copy();u=np.clip((rest[:,0]+.475)/.95,0,1)
    x[:,2]=.0001*np.sin(np.pi*u)**2*(1+.15*np.sin(2*np.pi*rest[:,1]/np.ptp(rest[:,1])))
    x[np.abs(rest[:,0])>=.475-1e-10,2]=0
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--base',type=int,default=None,help='Optional legacy doubling hierarchy; omit for 4k/10k/18k')
    p.add_argument('--width',type=float,default=.7,help='Cloth width in metres; length stays 1 m')
    p.add_argument('--resume-from',type=Path)
    p.add_argument('--resume-step',type=int)
    p.add_argument('--resume-strain-stiffness',type=float,default=1000.)
    p.add_argument('--allow-boundary-revision',action='store_true',help='Allow a verified exact-DBC-only source revision at a checkpoint')
    p.add_argument('--allow-rebuild',action='store_true',help='Allow a different binary compiled from an identical source manifest')
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--dt',type=float,default=.01)
    p.add_argument('--start-level',type=int,default=0);p.add_argument('--max-level',type=int,default=0)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--max-newton',type=int,default=1500)
    p.add_argument('--boundary-tolerance',type=float,default=1e-4)
    p.add_argument('--tolerance',type=float,default=1e-4);p.add_argument('--method',choices=['semi','full','velpro'],default='semi')
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    a=p.parse_args()
    if not 0<=a.start_level<=a.max_level<=2 or (a.base is not None and (a.base%40 or a.base<40)) or a.dt<=0 or a.steps<1:p.error('Invalid levels, base, steps or dt')
    os.environ.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false')
    import numpy as np
    from cipc_pd import NativeProxy,load_hierarchy,residual_diagnostics
    from progressive.integrators import predict
    out=a.output.resolve();assets=out/'assets'
    args=argparse.Namespace(pin_left=False,no_contact=False,gravity=0.,dt=a.dt,tolerance=a.tolerance,
        friction=0.,density=200.,young=30000.,poisson=.3,thickness=.0002,
        strain_limit=1.1,strain_activation=1.05,contact_distance=.001)
    a.time_offset=0.;resume_x=None;resume_v=None;parent_meta=None
    if a.resume_from is not None:
        if a.start_level!=0 or a.max_level!=0 or a.resume_step is None or a.resume_step<1:
            p.error('Checkpoint continuation currently supports L0 only, with a positive resume step')
        a.resume_from=a.resume_from.resolve()
        parent_meta=json.loads((a.resume_from/'run.json').read_text())
        if parent_meta.get('segments'):raise ValueError('Resume from a native segment, not an assembled presentation trajectory')
        if parent_meta['levels'][0]['completed_steps']<a.resume_step:raise ValueError('Checkpoint is not accepted')
        for key,value in vars(args).items():
            if key!='dt' and parent_meta['material'][key]!=value:raise ValueError('Changed checkpoint material: '+key)
        old_dt=parent_meta['parameters']['dt']
        a.time_offset=parent_meta['parameters'].get('time_offset',0)+a.resume_step*old_dt
        saved=np.load(a.resume_from/'L0/positions.npy',mmap_mode='r')
        resume_x=saved[a.resume_step].copy();resume_v=(resume_x-saved[a.resume_step-1])/old_dt
    J,D=load_native(a.source,a.build)
    native_manifest=json.loads((a.source/'pd_manifest.json').read_text())
    if parent_meta is not None and parent_meta['binary_sha256']!=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest():
        if not (a.allow_boundary_revision or a.allow_rebuild):raise ValueError('Checkpoint native binary mismatch')
        old_manifest=json.loads((Path(parent_meta['parameters']['source'])/'pd_manifest.json').read_text())
        if a.allow_rebuild and old_manifest!=native_manifest:raise ValueError('Rebuild continuation requires identical source manifests')
        parent_build=json.loads((Path(parent_meta['parameters']['build'])/'pd_build.json').read_text())
        if parent_build['binary_sha256']!=parent_meta['binary_sha256']:raise ValueError('Parent binary provenance changed')
        if any(q.get('moving_dbc')!='feasible_exact_endpoint_then_constrained_newton' or q.get('exact_dbc_tolerance')!=1e-12 for q in (old_manifest,native_manifest)):
            raise ValueError('Boundary revision requires exact DBC in both binaries')
        for key in ('verified_source_files','elastic_hessian'):
            if old_manifest[key]!=native_manifest[key]:raise ValueError('Changed non-boundary source: '+key)
        old_derived=dict(old_manifest['derived_sha256']);new_derived=dict(native_manifest['derived_sha256'])
        for q in (old_derived,new_derived):q.pop('Library/FEM/Shell/IMPLICIT_EULER.h')
        if old_derived!=new_derived:raise ValueError('Changed non-boundary derived source')
    if native_manifest.get('exact_dbc_tolerance') is not None:
        a.boundary_tolerance=min(a.boundary_tolerance,native_manifest['exact_dbc_tolerance'])
    params={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('start_level','max_level','output')}
    if a.start_level==0:
        out.mkdir(parents=True,exist_ok=False);prepare(assets,a.base,a.width)
        (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
        m=dict(scene='twist',completed=False,status='initializing',parameters=params,material=vars(args),
            moving_dbc=native_manifest.get('moving_dbc','native_approximate_moving_dbc'),
            elastic_hessian='current_level_native_projected',levels=[],binary_sha256=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest(),
            sources_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/integrators.py']})
    else:
        m=json.loads((out/'run.json').read_text())
        if m['parameters']!=params or m['binary_sha256']!=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest():raise ValueError('Parent parameters/binary changed')
        for f,h in m['sources_sha256'].items():
            if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError('Source changed since coarse run')
        if len(m['levels'])!=a.start_level or not all(r['completed'] for r in m['levels']):raise ValueError('Invalid parent completion')
    h=load_hierarchy(assets,3)
    if parent_meta is not None:
        for level in range(3):
            with np.load(a.resume_from/f'assets/mesh_{level}.npz') as saved_mesh:
                np.testing.assert_array_equal(h.rests[level],saved_mesh['vertices'])
                np.testing.assert_array_equal(h.faces[level],saved_mesh['faces'])
        m['checkpoint']=dict(parent=str(a.resume_from),step=a.resume_step,time=a.time_offset,
            positions_sha256=hashlib.sha256((a.resume_from/'L0/positions.npy').read_bytes()).hexdigest(),
            velocity='Difference of last two accepted L0 positions divided by parent dt',
            strain_stiffness=a.resume_strain_stiffness)
        m['checkpoint']['parent_binary_sha256']=parent_meta['binary_sha256']
        m['checkpoint']['boundary_revision']=a.allow_boundary_revision
        m['checkpoint']['compiler_rebuild']=a.allow_rebuild
        m['checkpoint']['native_variant']=native_manifest.get('variant')
    sys.argv=['twist'];os.chdir(out);(out/'output').mkdir(exist_ok=True)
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
            sim.set_DBC(J.Vector3d(-.001,-1,-1),J.Vector3d(.0250001,2,2),z,z,axis,0)
            sim.set_DBC(J.Vector3d(.9749999,-1,-1),J.Vector3d(1.001,2,2),z,z,axis,0)
            selected=np.flatnonzero(np.abs(rest[:,0])>=.475-1e-10)
            if not np.array_equal(selected,pins):raise RuntimeError('Grip selection mismatch')
            initial=initial_position(rest) if resume_x is None else resume_x.copy()
            if resume_x is not None:
                initials[k]=resume_v.copy()
                sim.kappa_s=J.Vector2d(a.resume_strain_stiffness,0)
                sim.t=a.time_offset
            # pd_shell explicitly writes sim.X before evaluating energy; rest attributes remain planar.
            J.pd_shell(sim,initial,a.dt,0,False)
            if not np.array_equal(J.pd_positions(sim.X),initial):raise RuntimeError('Initial state mismatch')
            if np.max(np.abs(J.pd_velocity(sim.nodeAttr)))!=0:raise RuntimeError('Nonzero initial velocity')
            sim.MDBC_tmax=-1
            proxy=NativeProxy(h.to_finest[k],lambda x,dt,o,spd:J.pd_shell(fine,x,dt,o,spd))
            hook=J.PDHook(sim.X,len(rest),proxy,a.max_newton)
            x=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,len(rest),3))
            x[:]=np.nan;x[0]=initial;x.flush();tracks.append(x)
            r=dict(level=k,vertices=len(rest),completed=False,completed_steps=0,steps=[],pins=pins.tolist())
            m['levels'].append(r);m['status']='running';write_json(out/'run.json',m)
            sim.write(0)
            for step in range(1,a.steps+1):
                if (out/'STOP').exists():raise InterruptedError('STOP requested')
                wanted=target(rest,a.time_offset+step*a.dt);obj(root/'target.obj',wanted,faces)
                before_x=np.asarray(J.pd_positions(sim.X)).copy()
                J.FEM.Load_Dirichlet(str(root/'target.obj'),0,z,sim.DBC)
                if not np.array_equal(before_x,J.pd_positions(sim.X)):raise RuntimeError('Target loading teleported cloth')
                hook.set_prediction(predict(a.method,k,step-1,tracks,h.adjacent,a.dt,initials))
                residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
                before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(a.dt)
                pos=np.asarray(J.pd_positions(sim.X));err=float(np.max(np.abs(pos[pins]-wanted[pins])))
                # Moving native DBCs use a penalty solve; quantify their finite
                # tracking error instead of requiring bitwise fixed targets.
                if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or err>a.boundary_tolerance:raise RuntimeError(f'Invalid native step; boundary error {err}')
                x[step]=pos;x.flush()
                r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                    boundary_error=err,native_returned=True,preview_stop=False,**residual_diagnostics(residual,offset,a.tolerance)))
                r['completed_steps']=step;r['proxy_evaluations']=proxy.calls
                m['last_invocation_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)
                if step%10==0:print(f'TWIST L{k} {step}/{a.steps}',flush=True)
            r['completed']=True
            r['positions_sha256']=hashlib.sha256((root/'positions.npy').read_bytes()).hexdigest()
            del hook;hook=None
        m.update(completed=True,status='completed',scope='Requested levels only; coarse preview is not full hierarchy validation')
    except BaseException as e:m.update(status='failed',error=repr(e));raise
    finally:
        m['last_invocation_seconds']=time.perf_counter()-start
        write_json(out/'run.json',m)

if __name__=='__main__':main()
