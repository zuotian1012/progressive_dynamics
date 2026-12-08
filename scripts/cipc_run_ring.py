"""Coarse PD cloth pull through a fixed torus, with native moving cloth DBCs."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from cipc_run_pd import ROOT, load_native, make_scene, obj
from atomic_json import write_json


def target(rest, t, duration=5., travel=.85):
    u = min(1., max(0., t / duration))
    s = u**3 * (10 + u * (-15 + 6*u))
    x = rest.copy()
    x[:, 2] -= travel * s
    return x


def torus(inner_radius=.12, tube_radius=.015, major_segments=128, minor_segments=24):
    import numpy as np
    u, v = np.meshgrid(np.arange(major_segments)*2*np.pi/major_segments,
                       np.arange(minor_segments)*2*np.pi/minor_segments, indexing='ij')
    r = inner_radius + tube_radius + tube_radius*np.cos(v)
    x = np.stack((r*np.cos(u), r*np.sin(u), tube_radius*np.sin(v)), axis=-1).reshape(-1, 3)
    f = []
    for i in range(major_segments):
        for j in range(minor_segments):
            a = i*minor_segments+j
            b = ((i+1) % major_segments)*minor_segments+j
            c = ((i+1) % major_segments)*minor_segments+(j+1) % minor_segments
            d = i*minor_segments+(j+1) % minor_segments
            f.extend(((a,b,c),(a,c,d)))
    return x, np.asarray(f, dtype=np.int32)


def prepare(path, base, radius, grip_width=.075, initial_height=.30, travel=.85):
    import numpy as np
    from scipy.sparse import save_npz
    from cloth.mesh import grid, prolongation
    if grip_width < 0 or grip_width/2**.5 + .00108 >= radius:
        raise ValueError('Grip square and contact clearance must fit inside the ring opening')
    if initial_height <= .015+.00108 or travel <= 0:
        raise ValueError('Positive travel and an initially separated cloth are required')
    path.mkdir()
    meshes = [grid(base*2**k) for k in range(3)]
    for k, mesh in enumerate(meshes):
        x = np.column_stack((.6*(mesh.uv-.5), np.full(len(mesh.uv), initial_height)))
        pins = np.flatnonzero(np.max(np.abs(x[:,:2]), axis=1) <= grip_width/2+1e-12)
        np.savez(path/f'mesh_{k}.npz', vertices=x, faces=mesh.faces, pins=pins)
        if k:
            save_npz(path/f'map_{k-1}_{k}.npz', prolongation(meshes[k-1],mesh))
    x, f = torus(radius)
    np.savez(path/'obstacle.npz', vertices=x, faces=f)
    write_json(path/'scene.json', dict(scene='ring', cloth_size=.6, grip_width=grip_width,
        inner_radius=radius, tube_radius=.015, initial_height=initial_height,
        initial_surface_gap=initial_height-.015, final_grip_height=initial_height-travel,
        hierarchy='Three nested planar assets; only L0 is simulated, with L2 proxy elasticity.',
        boundary=('Central single vertex prescribed translation' if grip_width==0 else 'Central square prescribed translation')+'; no physical gripper, no floor.'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--base',type=int,default=16)
    p.add_argument('--radius',type=float,default=.12)
    p.add_argument('--gravity',type=float,default=9.81)
    p.add_argument('--grip-width',type=float,default=.075,help='Material grip square width; zero selects the single central vertex')
    p.add_argument('--initial-gap',type=float,default=.285,help='Vertical distance from ring top surface to initially horizontal cloth')
    p.add_argument('--end-height',type=float,default=-.55,help='Final constrained vertex height relative to ring center')
    p.add_argument('--dt',type=float,default=.01)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--pull-duration',type=float,default=5.)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-newton',type=int,default=1500)
    p.add_argument('--tolerance',type=float,default=1e-4)
    a=p.parse_args()
    a.initial_height=.015+a.initial_gap
    a.travel=a.initial_height-a.end_height
    if a.base<16 or a.base & (a.base-1) or min(a.dt,a.pull_duration,a.steps,a.radius)<=0 or a.gravity<0 or a.grip_width<0:
        p.error('Power-of-two base >=16, positive time/radius, nonnegative gravity and grip width required')
    if a.grip_width/2**.5+.00108>=a.radius:
        p.error('Grip square plus contact clearance does not fit in the opening; reduce --grip-width')
    if a.initial_gap<=.00108 or a.travel<=0:
        p.error('Initial gap must exceed contact clearance and end-height must be below initial height')
    os.environ.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false')
    import numpy as np
    from cipc_pd import NativeProxy,load_hierarchy,residual_diagnostics
    from progressive.integrators import predict
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    assets=out/'assets';prepare(assets,a.base,a.radius,a.grip_width,a.initial_height,a.travel)
    h=load_hierarchy(assets,3);rest=h.rests[0];faces=h.faces[0];n=len(rest)
    ob=np.load(assets/'obstacle.npz');bv,bf=ob['vertices'],ob['faces']
    pins=np.load(assets/'mesh_0.npz')['pins']
    args=argparse.Namespace(pin_left=False,no_contact=False,gravity=a.gravity,dt=a.dt,tolerance=a.tolerance,
        friction=0.,density=200.,young=30000.,poisson=.3,thickness=.00008,
        strain_limit=1.1,strain_activation=1.05,contact_distance=.001)
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    m=dict(scene='ring',completed=False,status='initializing',parameters={k:v for k,v in vars(a).items() if k!='output'},
        material=vars(args),method='semi',simulated_levels=[0],proxy_level=2,
        binary_sha256=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest(),
        sources_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/integrators.py']},levels=[])
    (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    m['assets_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in assets.iterdir()}
    write_json(out/'run.json',m)
    sys.argv=['ring'];os.chdir(out);(out/'output').mkdir()
    for k in range(3):obj(assets/f'cloth_{k}.obj',h.rests[k],h.faces[k])
    obj(assets/'obstacle.obj',bv,bf)
    fine=make_scene(J,D,out/'proxy',assets/'cloth_2.obj',None,args,proxy=True)
    root=out/'L0';root.mkdir()
    sim=make_scene(J,D,root/'raw',assets/'cloth_0.obj',assets/'obstacle.obj',args)
    z=J.Vector3d(0,0,0);axis=J.Vector3d(1,0,0)
    # Range is explicitly limited to cloth; the existing torus DBCs stay fixed.
    lo=.5-a.grip_width/1.2-1e-8;hi=.5+a.grip_width/1.2+1e-8
    sim.set_DBC_with_range(J.Vector3d(lo,lo,-1),J.Vector3d(hi,hi,2),z,z,axis,0,J.Vector4i(0,0,n,-1))
    sim.MDBC_tmax=-1
    proxy=NativeProxy(h.to_finest[0],lambda x,dt,o,spd:J.pd_shell(fine,x,dt,o,spd))
    hook=J.PDHook(sim.X,n,proxy,a.max_newton)
    x=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,n,3))
    ox=np.lib.format.open_memmap(root/'obstacle_positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,len(bv),3))
    x[:]=np.nan;ox[:]=np.nan;x[0]=rest;ox[0]=bv;x.flush();ox.flush()
    r=dict(level=0,vertices=n,completed=False,completed_steps=0,pins=pins.tolist(),steps=[])
    m['levels']=[r];m['status']='running';start=time.perf_counter()
    world_faces=np.vstack((faces,bf+n));initials=[np.zeros_like(rest)]
    try:
        for step in range(1,a.steps+1):
            if (out/'STOP').exists():raise InterruptedError('STOP requested')
            wanted=target(rest,step*a.dt,a.pull_duration,a.travel)
            # Load_Dirichlet indexes every DBC: provide a full cloth+ring target.
            obj(root/'target.obj',np.vstack((wanted,bv)),world_faces)
            before_x=np.asarray(J.pd_positions(sim.X)).copy()
            J.FEM.Load_Dirichlet(str(root/'target.obj'),0,z,sim.DBC)
            if not np.array_equal(before_x,J.pd_positions(sim.X)):raise RuntimeError('Target load teleported geometry')
            hook.set_prediction(predict('semi',0,step-1,[x],h.adjacent,a.dt,initials))
            residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
            r['attempting_step']=step;write_json(out/'run.json',m)
            before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(a.dt)
            pos=np.asarray(J.pd_positions(sim.X))
            err=float(np.max(np.abs(pos[pins]-wanted[pins])))
            obstacle_error=float(np.max(np.abs(pos[n:]-bv)))
            if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or err>1e-4 or obstacle_error>1e-8:
                raise RuntimeError(f'Invalid native step: grip error {err}, ring error {obstacle_error}')
            x[step]=pos[:n];ox[step]=pos[n:];x.flush();ox.flush()
            r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                boundary_error=err,obstacle_error=obstacle_error,converged=True,preview_stop=False,
                accepted_by='native_stopping',**residual_diagnostics(residual,offset,a.tolerance)))
            r.update(completed_steps=step,attempting_step=None,proxy_evaluations=proxy.calls)
            m['wall_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)
            if step%10==0:print(f'RING L0 {step}/{a.steps}, wall {m["wall_seconds"]:.1f}s',flush=True)
        r['completed']=True
        for name in ('positions','obstacle_positions'):
            r[name+'_sha256']=hashlib.sha256((root/f'{name}.npy').read_bytes()).hexdigest()
        m.update(completed=True,status='completed',scope='Requested L0-only preview completed; no fine-level trajectories simulated.')
    except BaseException as e:
        m.update(status='failed',error=repr(e));raise
    finally:
        write_json(out/'run.json',m)


if __name__=='__main__':main()
