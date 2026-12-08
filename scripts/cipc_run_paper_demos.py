"""Paper-inspired spin-cycle and shallow-basin demos on the native CPU bridge."""
import argparse, hashlib, json, os, shutil, sys, time
from datetime import datetime, timezone
from pathlib import Path
from cipc_run_pd import ROOT, load_native, make_scene, obj
from atomic_json import write_json


def angle(t):
    """C1 angular-speed ramp: rest, accelerate to 4 rad/s, halve speed."""
    def integral(u):
        u=max(0.,min(1.,u));return u**3-.5*u**4
    if t<=.8:return 0.
    if t<=1.6:return 3.2*integral((t-.8)/.8)
    if t<=3.2:return 1.6+4*(t-1.6)
    if t<=4:return 8+4*(t-3.2)-1.6*integral((t-3.2)/.8)
    return 10.4+2*(t-4)


def obstacle_target(rest,scene,t,spin_speed=4.,spin_axis='z',sphere_height=.52):
    import numpy as np
    x=rest.copy()
    if scene=='spin':
        theta=angle(t)*spin_speed/4.
        c,s=np.cos(theta),np.sin(theta)
        if spin_axis=='z':x[:,:2]=rest[:,:2]@np.array([[c,s],[-s,c]])
        elif spin_axis=='y':
            x=(rest-[0,0,sphere_height])@np.array([[c,0,-s],[0,1,0],[s,0,c]])+[0,0,sphere_height]
        else:raise ValueError('Unsupported spin axis')
    return x


def sphere():
    import numpy as np
    from scipy.spatial import ConvexHull
    p=(1+5**.5)/2
    x=np.array([(0,a,b*p) for a in (-1,1) for b in (-1,1)]+[(a,b*p,0) for a in (-1,1) for b in (-1,1)]+[(b*p,0,a) for a in (-1,1) for b in (-1,1)],float)
    x/=np.linalg.norm(x,axis=1)[:,None];f=ConvexHull(x).simplices
    for _ in range(2):
        vertices=x.tolist();mid={};faces=[]
        def midpoint(a,b):
            key=tuple(sorted((int(a),int(b))))
            if key not in mid:
                v=(x[a]+x[b])/2;v/=np.linalg.norm(v);mid[key]=len(vertices);vertices.append(v.tolist())
            return mid[key]
        for a,b,c in f:
            ab,bc,ca=midpoint(a,b),midpoint(b,c),midpoint(c,a)
            faces.extend(((a,ab,ca),(b,bc,ab),(c,ca,bc),(ab,bc,ca)))
        x=np.array(vertices);f=np.array(faces)
    tri=x[f];flip=np.einsum('ij,ij->i',np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),tri.mean(1))<0
    f[flip]=f[flip][:,[0,2,1]]
    return x*.28+[0,0,.52],f


def basin():
    import numpy as np
    # Closed solid of revolution: inner floor -> curved wall -> rolled rim -> underside.
    profile=[(.0,.055),(.18,.055),(.28,.065),(.35,.10),(.40,.17),(.43,.25),(.44,.31),(.447,.325),(.46,.33),(.473,.325),(.48,.31),(.47,.24),(.44,.15),(.39,.075),(.30,.028),(.18,.018),(0.,.018)]
    n=48;x=[];rings=[];faces=[]
    for r,z in profile:
        ring=[]
        for j in range(n if r else 1):
            ring.append(len(x));a=j*2*np.pi/n;x.append((r*np.cos(a),r*np.sin(a),z))
        rings.append(ring)
    for a,b in zip(rings[:-1],rings[1:]):
        for j in range(n):
            q=(j+1)%n
            if len(a)==1:faces.append((a[0],b[j],b[q]))
            elif len(b)==1:faces.append((a[j],b[0],a[q]))
            else:faces.extend(((a[j],b[j],b[q]),(a[j],b[q],a[q])))
    return np.array(x),np.array(faces)


def prepare(out,base,scene,cloth_size=.96,sphere_radius=.28,sphere_height=.52):
    import numpy as np
    from scipy.sparse import save_npz
    from cloth.mesh import grid,prolongation
    out.mkdir();meshes=[grid(base*2**k) for k in range(3)]
    for k,m in enumerate(meshes):
        u,v=m.uv.T
        if scene=='spin':x=np.column_stack((cloth_size*(u-.5)+.055,cloth_size*(v-.5),sphere_height+sphere_radius+.07+.025*(u-.5)))
        else:x=np.column_stack((.78*(u-.5)+.10,.78*(v-.5),.43+.06*(u-.5)))
        np.savez(out/f'mesh_{k}.npz',vertices=x,faces=m.faces)
        if k:save_npz(out/f'map_{k-1}_{k}.npz',prolongation(meshes[k-1],m))
    x,f=sphere() if scene=='spin' else basin()
    if scene=='spin':x=(x-[0,0,.52])*(sphere_radius/.28)+[0,0,sphere_height]
    np.savez(out/'obstacle.npz',vertices=x,faces=f)
    write_json(out/'scene.json',dict(scene=scene,cloth_pins=0,physical_floor=False,
        hierarchy='Nested planar rest; zero PSQ rest offsets.',
        inspiration='Progressive Dynamics 2024, Fig. 17' if scene=='spin' else 'Progressive Dynamics 2024, Figs. 15-16',
        scope='Locally designed geometry and motion, not the author scene or a paper-scale benchmark.',
        sphere_radius=sphere_radius if scene=='spin' else None,
        sphere_height=sphere_height if scene=='spin' else None,
        cloth_size=cloth_size if scene=='spin' else .78))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',choices=['spin','basin','needles'],required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--base',type=int,default=8);p.add_argument('--steps',type=int,default=250);p.add_argument('--dt',type=float,default=.02)
    p.add_argument('--start-level',type=int,default=0);p.add_argument('--max-level',type=int,default=2)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--max-newton',type=int,default=1500)
    p.add_argument('--friction',type=float,default=None);p.add_argument('--tolerance',type=float,default=1e-4)
    p.add_argument('--cloth-size',type=float,default=.96);p.add_argument('--sphere-radius',type=float,default=.28)
    p.add_argument('--sphere-height',type=float,default=.52);p.add_argument('--spin-speed',type=float,default=4.)
    p.add_argument('--spin-axis',choices=['z','y'],default='z')
    p.add_argument('--prepared-assets',help='Prepared basin hierarchy with maps, anchors, obstacle and scene.json')
    p.add_argument('--preview-gamma',type=float,default=0.,
                   help='Optional coarse no-descent stop threshold; finest level always disables it')
    p.add_argument('--drag-distance',type=float,default=0.,help='Needles L0: two front corners, +X metres')
    p.add_argument('--drag-start',type=float,default=2.)
    p.add_argument('--drag-duration',type=float,default=1.)
    p.add_argument('--method',choices=['semi','velpro'],default='semi')
    p.add_argument('--import-parent',help='Import a completed audited L0 into a new VelPro run')
    a=p.parse_args()
    if a.prepared_assets:
        if a.scene not in ('basin','needles'):p.error('Prepared assets support basin and needles')
        a.prepared_assets=str(Path(a.prepared_assets).resolve())
    if a.scene=='needles' and not a.prepared_assets:p.error('Needles require prepared assets')
    if a.drag_distance<0 or a.drag_start<0 or a.drag_duration<=0:p.error('Invalid drag motion')
    if a.drag_distance and a.scene!='needles':p.error('Two-corner dragging requires needles')
    if a.import_parent:
        a.import_parent=str(Path(a.import_parent).resolve())
        if a.start_level not in (1,2) or a.method!='velpro':p.error('Import requires VelPro continuation')
        if a.start_level==2 and not a.output.exists():p.error('L2 requires a completed L1 output')
    if a.drag_distance and abs(a.drag_start/a.dt-round(a.drag_start/a.dt))>1e-8:
        p.error('Drag start must align with the time grid')
    if not 0<=a.start_level<=a.max_level<=2 or a.dt<=0 or a.steps<1:p.error('Invalid levels/steps/dt')
    if not 0<=a.preview_gamma<1:p.error('Preview gamma must satisfy 0 <= gamma < 1')
    if min(a.cloth_size,a.sphere_radius,a.sphere_height,a.spin_speed)<=0:p.error('Positive geometry/speed required')
    if a.friction is None:a.friction=.5 if a.scene=='spin' else (0. if a.scene=='needles' else .3)
    os.environ.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false')
    import numpy as np
    from cipc_pd import NativeProxy,load_hierarchy,residual_diagnostics
    from progressive.integrators import predict
    out=a.output.resolve();assets=out/'assets'
    args=argparse.Namespace(pin_left=False,no_contact=False,gravity=9.81,dt=a.dt,tolerance=a.tolerance,
        friction=a.friction,density=200.,young=30000.,poisson=.3,thickness=.00008,
        strain_limit=1.1,strain_activation=1.05,contact_distance=.001)
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    params={k:v for k,v in vars(a).items() if k not in ('output','start_level','max_level')}
    binary=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest()
    if a.import_parent and not out.exists():
        parent=Path(a.import_parent);pm=json.loads((parent/'run.json').read_text())
        def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if pm['scene']!=a.scene or len(pm['levels'])!=1 or not pm['levels'][0]['completed']:
            raise ValueError('A completed matching L0 is required')
        if pm['levels'][0]['completed_steps']!=a.steps or pm['material']!=vars(args) or pm['binary_sha256']!=binary:
            raise ValueError('Parent steps, material or binary mismatch')
        for key in ('dt','drag_start','drag_duration','drag_distance'):
            if pm['parameters'][key]!=getattr(a,key):raise ValueError('Parent motion mismatch: '+key)
        regenerated_obj=[]
        for name,digest in pm['assets_sha256'].items():
            path=parent/'assets'/name
            if sha(path)==digest:continue
            # The original runner hashes copied Windows assets, then rewrites
            # auxiliary OBJ files in Linux. Verify their full geometry against
            # the hash-checked authoritative NPZ, rather than ignore the mismatch.
            if name in ('cloth_0.obj','cloth_1.obj','cloth_2.obj','obstacle.obj'):
                npz='obstacle.npz' if name=='obstacle.obj' else name.replace('cloth_','mesh_').replace('.obj','.npz')
                if sha(parent/'assets'/npz)!=pm['assets_sha256'][npz]:raise ValueError('Changed authoritative NPZ')
                data=np.load(parent/'assets'/npz);lines=path.read_text().splitlines()
                vertices=np.array([[float(v) for v in line.split()[1:]] for line in lines if line.startswith('v ')])
                faces=np.array([[int(v)-1 for v in line.split()[1:]] for line in lines if line.startswith('f ')])
                if not np.array_equal(vertices,data['vertices']) or not np.array_equal(faces,data['faces']):
                    raise ValueError('Parent auxiliary OBJ geometry differs: '+name)
                regenerated_obj.append(name)
            else:raise ValueError('Changed parent asset: '+name)
        for name in ('positions','obstacle_positions'):
            if sha(parent/f'L0/{name}.npy')!=pm['levels'][0][name+'_sha256']:raise ValueError('Changed parent trajectory')
        for name in ('scripts/cipc_pd.py','scripts/cipc_run_pd.py','progressive/integrators.py'):
            digest=next(v for key,v in pm['sources_sha256'].items() if key.endswith('/'+name))
            if sha(ROOT/name)!=digest:raise ValueError('Parent numerical implementation changed')
        snapshot_hash=next(v for key,v in pm['sources_sha256'].items() if key.endswith('/cipc_run_paper_demos.py'))
        if sha(parent/'runner_snapshot.py')!=snapshot_hash:raise ValueError('Invalid parent runner snapshot')
        ap=parent/('audit.json' if (parent/'audit.json').exists() else 'audit_prefix.json')
        audit=json.loads(ap.read_text())
        if not audit['passed'] or audit['levels'][0]['steps']!=a.steps or audit['levels'][0]['positions_sha256']!=pm['levels'][0]['positions_sha256']:
            raise ValueError('Full parent saved-state audit required')
        out.mkdir(parents=True);shutil.copytree(parent/'assets',assets);(out/'L0/raw').mkdir(parents=True)
        for name in ('positions.npy','obstacle_positions.npy','raw/counter.txt','raw/residual.txt'):
            shutil.copy2(parent/'L0'/name,out/'L0'/name)
        shutil.copy2(parent/'run.json',out/'parent_run_snapshot.json');shutil.copy2(ap,out/'parent_audit_snapshot.json')
        m=json.loads(json.dumps(pm));m.update(completed=False,status='initializing',parameters=params,method=a.method,
            parent=dict(path=str(parent),run_sha256=sha(parent/'run.json')),current_level=1,
            sources_sha256={str(f):sha(f) for f in [Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/integrators.py',ROOT/'progressive/prolongation.py']})
        m['levels'][0]['imported_from']=str(parent/'L0')
        m['verified_regenerated_parent_obj']=regenerated_obj
        m['assets_sha256']={f.name:sha(f) for f in assets.iterdir() if f.is_file()}
        if m.get('drag'):m['levels'][0]['drag']=m.pop('drag')
        (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes());write_json(out/'run.json',m)
    elif a.start_level==0:
        out.mkdir(parents=True,exist_ok=False)
        if a.prepared_assets:
            shutil.copytree(a.prepared_assets,assets)
        else:
            prepare(assets,a.base,a.scene,a.cloth_size,a.sphere_radius,a.sphere_height)
        (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
        m=dict(scene=a.scene,completed=False,status='initializing',parameters=params,material=vars(args),levels=[],
            elastic_hessian='current_level_native_projected',binary_sha256=binary,
            sources_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/integrators.py']})
        m['assets_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in assets.iterdir() if f.is_file()}
    else:
        m=json.loads((out/'run.json').read_text())
        if m['parameters']!=params or m['binary_sha256']!=binary:raise ValueError('Changed parameters/binary')
        for f,digest in m['sources_sha256'].items():
            if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=digest:raise ValueError('Changed simulation source')
        if len(m['levels'])!=a.start_level or not all(r['completed'] for r in m['levels']):raise ValueError('Incomplete parent')
        for name,digest in m.get('assets_sha256',{}).items():
            if hashlib.sha256((assets/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed simulation assets')
    h=load_hierarchy(assets,3);ob=np.load(assets/'obstacle.npz');bv,bf=ob['vertices'],ob['faces']
    sys.argv=['paper_demo'];os.chdir(out);(out/'output').mkdir(exist_ok=True)
    paths=[]
    for k in range(3):
        path=assets/f'cloth_{k}.obj';obj(path,h.rests[k],h.faces[k]);paths.append(path)
    obstacle=assets/'obstacle.obj';obj(obstacle,bv,bf)
    fine=make_scene(J,D,out/'proxy',paths[2],None,args,proxy=True)
    tracks=[np.load(out/f'L{k}/positions.npy',mmap_mode='r') for k in range(a.start_level)]
    initials=[np.zeros_like(x) for x in h.rests];hook=None
    try:
        for k in range(a.start_level,a.max_level+1):
            root=out/f'L{k}';root.mkdir();rest=h.rests[k];n=len(rest)
            sim=make_scene(J,D,root/'raw',paths[k],obstacle,args);sim.MDBC_tmax=-1
            proxy=NativeProxy(h.to_finest[k],lambda x,dt,o,spd:J.pd_shell(fine,x,dt,o,spd))
            hook=J.PDHook(sim.X,n,proxy,a.max_newton)
            effective_gamma=a.preview_gamma if k<2 else 0.
            hook.configure_preview(k,2,effective_gamma)
            x=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,n,3));x[:]=np.nan;x[0]=rest;x.flush();tracks.append(x)
            ox=np.lib.format.open_memmap(root/'obstacle_positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,len(bv),3));ox[:]=np.nan;ox[0]=bv;ox.flush()
            r=dict(level=k,vertices=n,completed=False,completed_steps=0,steps=[],
                   preview_gamma=effective_gamma,preview_stopped_steps=0,native_converged_steps=0)
            r['method']=a.method;r['parent_level']=k-1 if k else None
            m['levels'].append(r);m['status']='running';m['current_level']=k;write_json(out/'run.json',m)
            grip_ids=None;grip_rest=None
            for step in range(1,a.steps+1):
                if (out/'STOP').exists():raise InterruptedError('STOP requested')
                grip_target=None
                if a.drag_distance and step>round(a.drag_start/a.dt):
                    before_grip=np.asarray(J.pd_positions(sim.X)).copy()
                    if grip_ids is None:
                        side=round(n**.5)
                        if side*side!=n:raise ValueError('Regular square cloth grid required')
                        grip_ids=np.array([side-1,n-1],dtype=int)
                        grip_rest=before_grip[grip_ids].copy()
                        z=J.Vector3d(0,0,0);axis=J.Vector3d(1,0,0)
                        for idx in grip_ids:
                            sim.set_DBC_with_range(J.Vector3d(-1,-1,-1),J.Vector3d(2,2,2),
                                z,z,axis,0,J.Vector4i(int(idx),0,int(idx)+1,-1))
                        r['drag']=dict(pins=grip_ids.tolist(),capture_positions=grip_rest.tolist(),
                            start=a.drag_start,duration=a.drag_duration,distance=a.drag_distance,
                            direction=[1,0,0],motion='quintic smoothstep; fixed capture heights',
                            constraint='two point Dirichlet grips; no physical gripper geometry')
                    u=float(np.clip((step*a.dt-a.drag_start)/a.drag_duration,0,1))
                    shift=a.drag_distance*(10*u**3-15*u**4+6*u**5)
                    grip_target=grip_rest+[shift,0,0]
                    target=before_grip.copy();target[n:]=bv;target[grip_ids]=grip_target
                    obj(root/'target.obj',target,np.vstack((h.faces[k],bf+n)))
                    J.FEM.Load_Dirichlet(str(root/'target.obj'),0,J.Vector3d(0,0,0),sim.DBC)
                    if not np.array_equal(before_grip,J.pd_positions(sim.X)):
                        raise RuntimeError('Gripper target load changed current positions')
                wanted=obstacle_target(bv,a.scene,step*a.dt,a.spin_speed,a.spin_axis,a.sphere_height)
                if a.scene=='spin':
                    obj(root/'target.obj',wanted,bf);before_x=np.asarray(J.pd_positions(sim.X)).copy()
                    J.FEM.Load_Dirichlet(str(root/'target.obj'),n,J.Vector3d(0,0,0),sim.DBC)
                    if not np.array_equal(before_x,J.pd_positions(sim.X)):raise RuntimeError('Target load teleported geometry')
                prediction=predict(a.method,k,step-1,tracks,h.adjacent,a.dt,initials)
                prediction_error=0.
                if a.method=='velpro' and k:
                    delta=tracks[k-1][step-1]-tracks[k-1][step-2] if step>1 else a.dt*initials[k-1]
                    expected=x[step-1]+h.adjacent[k-1].U@delta
                    prediction_error=float(np.max(np.abs(prediction-expected)))
                    if prediction_error>1e-12:raise ValueError('VelPro prediction mismatch')
                hook.set_prediction(prediction)
                residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
                r['attempting_step']=step;r['attempting_since_utc']=datetime.now(timezone.utc).isoformat()
                write_json(out/'run.json',m)
                before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(a.dt)
                preview=dict(hook.preview_info())
                if preview['stopped'] and (k==2 or effective_gamma<=0):
                    raise RuntimeError('Preview stop on a level requiring native convergence')
                pos=np.asarray(J.pd_positions(sim.X));err=float(np.max(np.abs(pos[n:]-wanted)))
                # Match native IMPLICIT_EULER.h / Compute_DBC_Dist2: the
                # moving penalty is released after 99% L2 target progress.
                displacement=float(np.linalg.norm(wanted-ox[step-1]))
                error_l2=float(np.linalg.norm(pos[n:]-wanted))
                tracking_ratio=error_l2/displacement if displacement>1e-12 else 0.
                boundary_ok=(tracking_ratio<=.0100001 if displacement>1e-12 else error_l2<1e-8) and err<.001
                grip_error=0.;grip_ratio=0.
                if grip_target is not None:
                    grip_error=float(np.max(np.abs(pos[grip_ids]-grip_target)))
                    delta=float(np.linalg.norm(grip_target-before_grip[grip_ids]))
                    ge=float(np.linalg.norm(pos[grip_ids]-grip_target))
                    grip_ratio=ge/delta if delta>1e-12 else 0.
                    if grip_error>=.001 or (grip_ratio>.0100001 if delta>1e-12 else ge>=1e-8):
                        raise RuntimeError(f'Gripper tracking failed: error={grip_error}, ratio={grip_ratio}')
                if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or not boundary_ok:raise RuntimeError(f'Invalid native step, boundary error {err}, relative {tracking_ratio}')
                x[step]=pos[:n];ox[step]=pos[n:];x.flush();ox.flush()
                r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                    boundary_error=err,boundary_relative_l2=tracking_ratio,
                    grip_error=grip_error,grip_relative_l2=grip_ratio,
                    prediction_check_max_abs=prediction_error,
                    converged=not preview['stopped'],preview_stop=preview['stopped'],preview_info=preview,
                    accepted_by='coarse_preview' if preview['stopped'] else 'native_convergence',
                    **residual_diagnostics(residual,offset,a.tolerance)))
                r['preview_stopped_steps']+=int(preview['stopped'])
                r['native_converged_steps']+=int(not preview['stopped'])
                r['attempting_step']=None;r['attempting_since_utc']=None
                r['completed_steps']=step;r['proxy_evaluations']=proxy.calls;write_json(out/'run.json',m)
                if step%10==0:print(f'{a.scene} L{k} {step}/{a.steps}',flush=True)
            r['completed']=True
            for name in ('positions','obstacle_positions'):r[name+'_sha256']=hashlib.sha256((root/f'{name}.npy').read_bytes()).hexdigest()
            m['status']='level_ready';write_json(out/'run.json',m)
            del hook;hook=None
        m.update(completed=a.max_level==2,status='completed' if a.max_level==2 else 'coarse_ready')
    except BaseException as e:m.update(status='failed',error=repr(e));raise
    finally:write_json(out/'run.json',m)


if __name__=='__main__':main()
