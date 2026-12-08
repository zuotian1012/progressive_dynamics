"""L0 PD square cloth falling onto the top edge of an orthogonal vertical plate."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from cipc_run_pd import ROOT, load_native, make_scene, obj
from atomic_json import write_json


def prepare(out):
    import numpy as np
    from scipy.sparse import save_npz
    from cloth.mesh import grid, prolongation
    from cipc_pd import load_hierarchy
    out.mkdir()
    meshes = [grid(n) for n in (64, 100, 128)]
    for k, mesh in enumerate(meshes):
        u, v = mesh.uv.T
        rest = np.column_stack((u-.5, np.zeros(len(u)), v+.1))
        np.savez(out/f'mesh_{k}.npz', vertices=rest, faces=mesh.faces)
        if k:
            save_npz(out/f'map_{k-1}_{k}.npz', prolongation(meshes[k-1], mesh))
    # Explicit material-space containing faces, also for the composed L0 -> L2 map.
    for i, j in ((0,1),(1,2),(0,2)):
        n = meshes[i].segments
        q = meshes[j].uv*n
        cell = np.minimum(np.floor(q).astype(int), n-1)
        s, t = (q-cell).T
        anchors = 2*(cell[:,1]*n+cell[:,0])+(s<t).astype(int)
        np.save(out/f'anchors_{i}_{j}.npy', anchors)
    bv = np.array([[x,y,z] for x in (-.025,.025) for y in (-.5,.5) for z in (-1.,0.)])
    from scipy.spatial import ConvexHull
    bf = ConvexHull(bv).simplices.copy()
    tri = bv[bf]
    flip = np.einsum('ij,ij->i',np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),tri.mean(1)-bv.mean(0))<0
    bf[flip] = bf[flip][:,[0,2,1]]
    np.savez(out/'obstacle.npz', vertices=bv, faces=bf)
    h = load_hierarchy(out,3)
    checks=[]
    for k, transfer in enumerate(h.to_finest):
        error = float(np.max(np.abs(transfer.position(h.rests[k])-h.rests[2])))
        assert error<1e-12 and transfer.zero_offset
        checks.append(dict(level=k,vertices=len(h.rests[k]),triangles=len(h.faces[k]),rest_error=error))
    velocity = np.zeros_like(h.rests[0]);velocity[:,2]=-1.
    u,v = meshes[0].uv.T
    velocity[:,1] = .01*np.sin(np.pi*u)*np.sin(np.pi*v)
    np.save(out/'initial_velocity_0.npy',velocity)
    for k in (1,2):
        velocity = h.adjacent[k-1].U@velocity
        np.save(out/f'initial_velocity_{k}.npy',velocity)
    write_json(out/'scene.json',dict(scene='vertical_plate',cloth_size=[1,1],cloth_plane='XZ',
        plate_width_height_thickness=[1,1,.05],plate_plane='YZ',gap=.1,
        velocity='-1 m/s Z; smooth 0.01 m/s Y perturbation sampled on L0 and prolonged',
        hierarchy=checks,proxy_map='Composition U12 @ U01; explicit material-space anchors; zero rest offsets'))
    return h,bv,bf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--dt',type=float,default=.01)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--max-newton',type=int,default=1500)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    os.environ.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false')
    import numpy as np
    from cipc_pd import NativeProxy,residual_diagnostics
    from progressive.integrators import predict
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    assets=out/'assets';h,bv,bf=prepare(assets)
    if a.prepare_only:return
    args=argparse.Namespace(pin_left=False,no_contact=False,gravity=9.81,dt=a.dt,tolerance=1e-4,
        friction=.3,density=200.,young=30000.,poisson=.3,thickness=.00008,
        strain_limit=1.1,strain_activation=1.05,contact_distance=.001)
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    m=dict(scene='vertical_plate',completed=False,status='initializing',
        parameters={k:v for k,v in vars(a).items() if k!='output'},material=vars(args),
        method='PD L0 (common base of semi/full/velpro)',simulated_levels=[0],proxy_level=2,
        elastic_hessian='current_level_native_projected',binary_sha256=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest(),
        sources_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/integrators.py',ROOT/'progressive/prolongation.py']},levels=[])
    (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    m['assets_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in assets.iterdir()}
    write_json(out/'run.json',m)
    sys.argv=['vertical_plate'];os.chdir(out);(out/'output').mkdir()
    for k in range(3):obj(assets/f'cloth_{k}.obj',h.rests[k],h.faces[k])
    obj(assets/'obstacle.obj',bv,bf)
    fine=make_scene(J,D,out/'proxy',assets/'cloth_2.obj',None,args,proxy=True)
    root=out/'L0';root.mkdir();rest=h.rests[0];n=len(rest)
    sim=make_scene(J,D,root/'raw',assets/'cloth_0.obj',assets/'obstacle.obj',args);sim.MDBC_tmax=-1
    initial=np.load(assets/'initial_velocity_0.npy')
    velroot=out/'initial_velocity';velroot.mkdir()
    world=np.vstack((rest,bv));wf=np.vstack((h.faces[0],bf+n));vel=np.vstack((initial,np.zeros_like(bv)))
    obj(velroot/'0.obj',world-a.dt*vel,wf);obj(velroot/'1.obj',world,wf)
    sim.load_velocity(str(velroot),1,a.dt)
    assert np.max(np.abs(J.pd_velocity(sim.nodeAttr)-vel))<1e-12
    assert np.max(np.abs(J.pd_positions(sim.X)-world))<1e-12
    proxy=NativeProxy(h.to_finest[0],lambda x,dt,o,spd:J.pd_shell(fine,x,dt,o,spd))
    hook=J.PDHook(sim.X,n,proxy,a.max_newton);hook.configure_preview(0,2,0.)
    x=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,n,3))
    ox=np.lib.format.open_memmap(root/'obstacle_positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,len(bv),3))
    x[:]=np.nan;ox[:]=np.nan;x[0]=rest;ox[0]=bv;x.flush();ox.flush()
    r=dict(level=0,vertices=n,triangles=len(h.faces[0]),completed=False,completed_steps=0,steps=[])
    m['levels']=[r];m['status']='running';start=time.perf_counter()
    try:
        for step in range(1,a.steps+1):
            if (out/'STOP').exists():raise InterruptedError('STOP requested')
            hook.set_prediction(predict('semi',0,step-1,[x],h.adjacent,a.dt,[initial]))
            residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
            r['attempting_step']=step;write_json(out/'run.json',m)
            before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(a.dt)
            pos=np.asarray(J.pd_positions(sim.X));err=float(np.max(np.abs(pos[n:]-bv)))
            preview=dict(hook.preview_info())
            if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or err>1e-12 or preview['stopped']:
                raise RuntimeError(f'Invalid native step: obstacle error {err}, preview {preview}')
            x[step]=pos[:n];ox[step]=pos[n:];x.flush();ox.flush()
            r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                obstacle_error=err,converged=True,preview_stop=False,accepted_by='native_stopping',
                **residual_diagnostics(residual,offset,args.tolerance)))
            r.update(completed_steps=step,attempting_step=None,proxy_evaluations=proxy.calls)
            m['wall_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)
            if step%10==0:print(f'PLATE L0 {step}/{a.steps}, wall {m["wall_seconds"]:.1f}s',flush=True)
        r['completed']=True
        for name in ('positions','obstacle_positions'):
            r[name+'_sha256']=hashlib.sha256((root/f'{name}.npy').read_bytes()).hexdigest()
        m.update(completed=True,status='completed',scope='Requested L0 only; L2 proxy elasticity, no L1/L2 trajectories.')
    except BaseException as e:
        m.update(status='failed',error=repr(e));raise
    finally:write_json(out/'run.json',m)


if __name__=='__main__':main()
