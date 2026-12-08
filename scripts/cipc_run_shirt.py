"""C-IPC shirt: root L1 or adjacent-level VelPro up to finest L3."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from cipc_run_pd import ROOT,load_native,make_scene,obj,save_json


def run(a):
    import numpy as np
    from scipy.sparse import load_npz,eye
    from progressive.prolongation import ShellProlongation
    from cipc_pd import NativeProxy,residual_diagnostics
    from cipc_shirt_parent import load_parent,velpro_prediction
    inputs,out,assets=a.inputs.resolve(),a.output.resolve(),a.assets.resolve()
    preview_gamma=getattr(a,'preview_gamma',0.)
    level=getattr(a,'level',1)
    parent_path=getattr(a,'parent',None)
    if level>1 and (parent_path is None or a.elastic_model!='psq'):
        raise ValueError('Refined levels require --parent and PSQ/finest-identity elasticity')
    if level==3 and preview_gamma:raise ValueError('Finest L3 forbids coarse preview stopping')
    if level==1 and parent_path is not None:raise ValueError('Independent L1 does not take a parent')
    if preview_gamma and a.elastic_model!='psq':raise ValueError('Preview stop is only for the coarse PSQ solve')
    manifest=json.loads((inputs/'manifest.json').read_text())
    if abs(a.dt-manifest['dt'])>1e-15:raise ValueError('dt must match the exported scene manifest')
    for name,digest in manifest['files_sha256'].items():
        if hashlib.sha256((inputs/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed input {name}')
    for name,digest in manifest['source_hashes'].items():
        path=assets/Path(name.replace('\\','/')).name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed asset {path}')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    if not 1<=a.steps<=manifest['steps']:raise ValueError('Invalid step count')
    parent,parent_info=load_parent(parent_path,inputs,assets,manifest,a) if level>1 else (None,None)
    J,Drivers=load_native(a.source,a.build)
    if parent_info and parent_info['binary_sha256']!=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest():
        raise ValueError('Parent and child must use the same native binary')
    out.mkdir(parents=True);old_cwd=Path.cwd();os.chdir(out);(out/'output').mkdir()
    sys.argv=[f'cipc_shirt_L{level}']
    mesh=np.load(assets/f'mesh_{level}.npz');fine_mesh=np.load(assets/'mesh_3.npz')
    rest,faces=mesh['vertices'],mesh['faces'];n=len(rest)
    U=eye(n,format='csr') if level==3 else load_npz(assets/'map_2_3.npz')
    if level==1:U=U@load_npz(assets/'map_1_2.npz')
    transfer=ShellProlongation(rest,fine_mesh['vertices'],faces,U,
        None if level==3 else np.load(assets/f'anchors_{level}_3.npy'))
    parent_U=load_npz(assets/f'map_{level-1}_{level}.npz') if parent is not None else None
    targets=np.load(inputs/'targets.npy',mmap_mode='r')
    robots=[np.load(inputs/f'robot_{i}.npz') for i in range(len(manifest['objects']))]
    table=np.load(inputs/'table.npz')
    local_vertices=[table['vertices']]+[r['vertices'] for r in robots]
    obstacle_faces=[];offset=0
    for f,v in zip([table['faces']]+[r['faces'] for r in robots],local_vertices):
        obstacle_faces.append(f+offset);offset+=len(v)
    obstacle_faces=np.vstack(obstacle_faces)
    def obstacle_vertices(step):
        return np.vstack([table['vertices']]+[r['vertices']@targets[step,i,:3,:3].T+targets[step,i,:3,3] for i,r in enumerate(robots)])
    class Scene(Drivers.FEMDiscreteShellBase):
        def register_logger(self):
            self.output_folder=str(out/'raw')+'/';(out/'raw/log').mkdir(parents=True,exist_ok=True)
            J.Set_Parameter('Basic.log_folder',str(out/'raw/log')+'/')
    state=dict(backend=('C-IPC native finest L3 elasticity (identity PSQ)' if level==3 else
        f'C-IPC native + PSQ L{level}-to-L3') if a.elastic_model=='psq' else 'C-IPC native Direct L1 control',
        elastic_model=a.elastic_model,elastic_hessian='current_level_native_projected',
        level=level,vertices=n,faces=len(faces),
        elastic_mapping='identity' if level==3 else ('PSQ' if a.elastic_model=='psq' else 'native-direct'),
        method='velpro' if parent is not None else 'direct-root',parent=parent_info,
        prediction=f'x_L{level}[n] + U_{level-1}_{level} (x_L{level-1}[n] - x_L{level-1}[n-1]); native adds h^2 gravity' if parent is not None else 'x[n] + h v[n]; native adds h^2 gravity',
        completed=False,status='initializing',completed_steps=0,steps=a.steps,full_demo_steps=manifest['steps'],dt=a.dt,
        scene=manifest.get('scene','fold'),acceptance=('native convergence only; finest level forbids coarse preview stop' if level==3 else
            'native convergence or explicitly labelled coarse preview stop; residual history diagnostic only'),
        preview_gamma=preview_gamma,preview_stopped_steps=0,strictly_converged_steps=0,
        preview_threshold_basis='Trial configuration, same order as native tiny-step threshold; not an authenticated paper constant',
        assets=str(assets),inputs=str(inputs),input_manifest=manifest,proxy_vertices=len(fine_mesh['vertices']) if a.elastic_model=='psq' else 0,
        started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
        binary_sha256=hashlib.sha256(Path(J.__file__).read_bytes()).hexdigest(),
        native_build=json.loads((a.build/'pd_build.json').read_text()),
        strict_actual_residual_history=json.loads((a.source/'pd_manifest.json').read_text()).get('strict_actual_residual_history',False),
        parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/prolongation.py',
             ROOT/'scripts/cipc_shirt_parent.py',ROOT/'progressive/integrators.py']},
        limitations=manifest['limitations']+(['Finest identity transfer: native elastic derivatives, no offset approximation'] if level==3 else
            ['Frozen-offset PSQ derivatives; native C-IPC stopping logic'] if a.elastic_model=='psq' else
            ['Direct control: native L1 elasticity replaces L3 proxy; this is not a successful PSQ reproduction'])+[
            'Current-level native strain/contact; C-IPC offset uses full cloth thickness',
            'Rigid-rigid collision exclusion follows native all-Dirichlet filtering'])
    save_json(out/'run.json',state);start=time.perf_counter();hook=None
    try:
        sim=Scene('double',3);zero,axis=J.Vector3d(0,0,0),J.Vector3d(1,0,0)
        sim.add_shell_3D(str(inputs/f'cloth_{level}.obj'),zero,zero,axis,0)
        for path in [inputs/'table.obj']+[inputs/f'robot_{i}.obj' for i in range(len(robots))]:
            vr=sim.add_shell_3D(str(path),zero,zero,axis,0)
            sim.set_DBC_with_range(J.Vector3d(-.1,-.1,-.1),J.Vector3d(1.1,1.1,1.1),zero,zero,axis,0,vr)
        sim.gravity=J.Vector3d(0,0,-9.81);sim.dt=sim.frame_dt=a.dt;sim.PNTol=a.tolerance
        sim.withCollision=True;sim.mu=1.;sim.epsv2=.01**2
        sim.initialize(200.,30000.,.3,.0002,0)
        sim.s=J.Vector2d(1.1,0);sim.sHat=J.Vector2d(1.05,1);sim.kappa_s=J.Vector2d(1000,0)
        sim.initialize_OIPC(.0015,.0002)
        components=2+len(robots)
        for j in range(components):
            for i in range(components):
                mu=2. if i==j==0 else (1. if {i,j}=={0,1} else (2.**.5 if i==0 or j==0 else 0.))
                sim.muComp.append(mu)
        sim.MDBC_tmax=-1 # targets explicitly loaded below; never apply old DBC velocities
        proxy=None
        if a.elastic_model=='psq':
            fine=make_scene(J,Drivers,out/'proxy',inputs/'cloth_3.obj',None,a,proxy=True)
            proxy=NativeProxy(transfer,lambda x,h,order,spd:J.pd_shell(fine,x,h,order,spd))
            hook=J.PDHook(sim.X,n,proxy,a.max_newton)
            if level==3:hook.configure_preview(3,3,0.)
            if preview_gamma:
                if not hasattr(hook,'configure_preview'):raise RuntimeError('Use /opt/cipc-preview build for preview stopping')
                hook.configure_preview(level,3,preview_gamma)
        positions=np.lib.format.open_memmap(out/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,n,3))
        positions[:]=np.nan;positions[0]=J.pd_positions(sim.X)[:n];positions.flush()
        np.save(out/'faces.npy',faces)
        boundary=np.lib.format.open_memmap(out/'boundary.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,offset,3))
        boundary[:]=np.nan;boundary[0]=J.pd_positions(sim.X)[n:];boundary.flush()
        np.save(out/'boundary_faces.npy',obstacle_faces)
        state.update(status='running',proxy_evaluations=proxy.calls if proxy else None);save_json(out/'run.json',state)
        sim.write(0)
        for step in range(1,a.steps+1):
            if (out/'STOP').exists():raise InterruptedError('STOP requested at accepted-step boundary')
            wanted=obstacle_vertices(step)
            obj(out/'boundary_target.obj',wanted,obstacle_faces)
            J.FEM.Load_Dirichlet(str(out/'boundary_target.obj'),n,zero,sim.DBC)
            current=J.pd_positions(sim.X)[:n];velocity=J.pd_velocity(sim.nodeAttr)[:n]
            prediction=(velpro_prediction(current,parent,parent_U,step,a.dt) if parent is not None
                        else current+a.dt*velocity)
            if hook is not None:hook.set_prediction(prediction)
            residual=out/'raw/residual.txt';start_byte=residual.stat().st_size if residual.exists() else 0
            before=sim.PNIterCount;tick=time.perf_counter();state['attempting_step']=step;save_json(out/'run.json',state)
            sim.current_frame=step;sim.advance_one_time_step(a.dt)
            diagnostic=residual_diagnostics(residual,start_byte,a.tolerance)
            preview=hook.preview_info() if hook is not None and hasattr(hook,'preview_info') else dict(stopped=False)
            if J.Get_Parameter('Terminate',False):raise RuntimeError('Native Terminate')
            x=np.asarray(J.pd_positions(sim.X));error=float(np.max(np.abs(x[n:]-wanted)))
            if not np.isfinite(x).all() or error>1e-8:raise RuntimeError(f'Invalid state or boundary target error: {error}')
            positions[step]=x[:n];boundary[step]=x[n:];positions.flush();boundary.flush()
            entry=dict(step=step,physical_time=step*a.dt,seconds=time.perf_counter()-tick,
                newton_iterations=sim.PNIterCount-before,**diagnostic,converged=not preview['stopped'],preview_stop=preview['stopped'],
                preview_info=preview,accepted_by='coarse_preview' if preview['stopped'] else 'native_convergence',
                boundary_target_error=error)
            if parent is not None:
                entry.update(parent_velocity_time_index=step-1,
                    injected_rms_speed=float(np.sqrt(np.mean(np.sum(((prediction-current)/a.dt)**2,axis=1)))))
            with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
            state.update(completed_steps=step,wall_seconds=time.perf_counter()-start,proxy_evaluations=proxy.calls if proxy else None)
            state['preview_stopped_steps']+=int(preview['stopped']);state['strictly_converged_steps']+=int(not preview['stopped'])
            save_json(out/'run.json',state)
            print(f'CIPC_SHIRT_ACCEPTED {step}/{a.steps} Newton={entry["newton_iterations"]} seconds={entry["seconds"]:.2f}',flush=True)
        state.update(completed=True,status='completed')
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        if 'sim' in locals():
            try:
                np.save(out/'failed_iterate.npy',J.pd_positions(sim.X))
                np.save(out/'failed_velocity.npy',J.pd_velocity(sim.nodeAttr))
                state['failed_iterate_is_not_accepted']=True
            except Exception as diagnostic_error:state['diagnostic_save_error']=repr(diagnostic_error)
        raise
    finally:
        state.update(wall_seconds=time.perf_counter()-start,finished_utc=datetime.now(timezone.utc).isoformat())
        save_json(out/'run.json',state);del hook;os.chdir(old_cwd)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--level',type=int,choices=[1,2,3],default=1)
    p.add_argument('--parent',type=Path,help='Completed adjacent coarser level for VelPro velocity prediction')
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    p.add_argument('--steps',type=int,default=3476);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-newton',type=int,default=1500);p.add_argument('--tolerance',type=float,default=.001)
    p.add_argument('--elastic-model',choices=['psq','direct'],default='psq',help='Direct is a separately labelled native L1 control')
    p.add_argument('--dt',type=float,default=1/120)
    p.add_argument('--preview-gamma',type=float,default=0.,help='Opt-in coarse preview tiny-line-search threshold (0 disables)')
    p.set_defaults(dt=1/120,pin_left=False,no_contact=False,gravity=9.81,friction=1.,density=200.,young=30000.,
                   poisson=.3,thickness=.0002,strain_limit=1.1,strain_activation=1.05,contact_distance=.0015)
    a=p.parse_args()
    os.environ['OMP_NUM_THREADS']=str(a.threads);os.environ['OPENBLAS_NUM_THREADS']=str(a.threads);os.environ['OMP_PROC_BIND']='false'
    run(a)


if __name__=='__main__':main()
