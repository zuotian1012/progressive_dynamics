"""Fresh CIPC L0/L1/L2 VelPro control; only friction changes from the reference."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from cipc_run_pd import ROOT, load_native, make_scene, obj
from atomic_json import write_json


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def save_array(path,array):
    import numpy as np
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.save(f,array);f.flush();os.fsync(f.fileno())
    check=np.load(temp)
    assert check.shape==array.shape and check.dtype==array.dtype and check.tobytes()==array.tobytes()
    temp.replace(path)
    return digest(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--friction',type=float,default=0.)
    p.add_argument('--reuse-l0',type=Path)
    p.add_argument('--refined-tolerance',type=float)
    p.add_argument('--match-l0-kappa',action='store_true')
    p.add_argument('--reference',type=Path)
    p.add_argument('--no-contact',action='store_true')
    p.add_argument('--horizontal-cloth',action='store_true')
    p.add_argument('--ground',action='store_true')
    a=p.parse_args()
    if not 1<=a.steps<=300 or not 0<=a.friction<=1:p.error('Invalid control parameters')
    if a.match_l0_kappa and not a.reuse_l0:p.error('--match-l0-kappa requires --reuse-l0')
    if a.no_contact and (a.reuse_l0 or a.match_l0_kappa):p.error('No-contact control must recompute all levels')
    if a.horizontal_cloth and (a.reuse_l0 or a.no_contact or a.match_l0_kappa):p.error('Horizontal cloth control requires fresh contact-enabled levels')
    if a.ground and (a.horizontal_cloth or a.reuse_l0 or a.no_contact or a.match_l0_kappa):p.error('Ground experiment requires fresh vertical-cloth contact-enabled levels')
    baseline=ROOT/'output/cipc_vertical_plate_velpro_L12_tol1e-3_20261205'
    if a.reference:baseline=a.reference.resolve()
    if a.reuse_l0:baseline=a.reuse_l0.resolve()
    reference=json.loads((baseline/'run.json').read_text())
    tolerances=dict(reference['tolerance_by_level'])
    if a.refined_tolerance is not None:
        if not 0<a.refined_tolerance<1:p.error('Invalid refined tolerance')
        tolerances.update({'1':a.refined_tolerance,'2':a.refined_tolerance})
    if a.reuse_l0:
        assert reference['completed'] and reference['method']=='velpro'
        assert reference['material']['friction']==a.friction
        assert json.loads((baseline/'control_audit.json').read_text())['passed']
        parent=next(r for r in reference['levels'] if r['level']==0)
        assert parent['completed'] and parent['completed_steps']>=a.steps
        assert parent['tolerance']==tolerances['0']
        for name in ('positions','obstacle_positions'):
            assert digest(baseline/'L0'/f'{name}.npy')==parent[name+'_sha256']
        for row in parent['steps']:
            assert digest(baseline/'L0/frames'/f"{row['step']:04d}.npy")==row['frame_sha256']
        expected=next(v for k,v in reference['sources_sha256'].items() if k.endswith(reference['runner_file']))
        assert digest(baseline/'runner_snapshot.py')==expected
    threads=reference['parameters']['threads']
    os.environ.update(OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS=str(threads),OMP_PROC_BIND='false')
    import numpy as np
    from cipc_pd import load_hierarchy,NativeProxy,residual_diagnostics
    from progressive.integrators import predict
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    assets=out/'assets';shutil.copytree(baseline/'assets',assets)
    for name,sha in reference['assets_sha256'].items():assert digest(assets/name)==sha
    if a.horizontal_cloth:
        for k in range(3):
            path=assets/f'mesh_{k}.npz'
            with np.load(path) as mesh:data={key:mesh[key].copy() for key in mesh.files}
            v=data['vertices'];old=v.copy()
            v[:,1]=old[:,2]-.6;v[:,2]=.1-old[:,1]
            np.savez(path,**data)
            obj(assets/f'cloth_{k}.obj',v,data['faces'])
    if a.ground:
        assert reference['scene']=='vertical_plate'
        path=assets/'obstacle.npz'
        with np.load(path) as obstacle:data={key:obstacle[key].copy() for key in obstacle.files}
        v=data['vertices'];old=v.copy()
        v[:,0]=-3*(old[:,2]+.5);v[:,1]=3*old[:,1];v[:,2]=old[:,0]-.025
        np.testing.assert_allclose(v.min(0),[-1.5,-1.5,-.05],rtol=0,atol=1e-12)
        np.testing.assert_allclose(v.max(0),[1.5,1.5,0],rtol=0,atol=1e-12)
        np.savez(path,**data);obj(assets/'obstacle.obj',v,data['faces'])
    asset_hashes={name:digest(assets/name) for name in reference['assets_sha256']}
    h=load_hierarchy(assets,3);b=np.load(assets/'obstacle.npz');bv,bf=b['vertices'],b['faces']
    initials=[np.load(assets/f'initial_velocity_{k}.npy') for k in range(3)]
    for k in (1,2):
        np.testing.assert_allclose(h.adjacent[k-1].U@initials[k-1],initials[k],rtol=0,atol=1e-12)
        np.testing.assert_allclose(h.adjacent[k-1].position(h.rests[k-1]),h.rests[k],rtol=0,atol=1e-12)
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    assert digest(J.__file__)==reference['binary_sha256'],'Use exactly the baseline native binary'
    material=dict(reference['material']);material['friction']=a.friction
    if a.no_contact:material['no_contact']=True
    if a.horizontal_cloth or a.ground:material['no_contact']=False
    dt=reference['parameters']['dt'];max_newton=reference['parameters']['max_newton']
    sources=[Path(__file__),ROOT/'scripts/cipc_pd.py',ROOT/'scripts/cipc_run_pd.py',ROOT/'progressive/integrators.py',ROOT/'progressive/prolongation.py']
    # All physics and transfer helpers must match the reference implementation.
    for source in sources[1:]:
        suffix=str(source.relative_to(ROOT)).replace('\\','/')
        expected=next(v for k,v in reference['sources_sha256'].items() if k.replace('\\','/').endswith('/'+suffix))
        assert digest(source)==expected,source
    m=dict(scene='vertical_plate',completed=False,status='initializing',method='velpro',simulated_levels=[0,1,2],
        proxy_level=2,elastic_hessian='current_level_native_projected',binary_sha256=digest(J.__file__),
        runner_file=Path(__file__).name,sources_sha256={str(f):digest(f) for f in sources},
        assets_sha256=asset_hashes,material=material,
        parameters=dict(steps=a.steps,dt=dt,threads=threads,max_newton=max_newton),
        tolerance_by_level=tolerances,levels=[],current_level=0,
        reference_run=str(baseline),reference_run_sha256=digest(baseline/'run.json'),
        controlled_change=dict(friction_before=reference['material']['friction'],friction_after=a.friction),
        scope='Fresh trajectories on every level; native stopping, no coarse preview, zero consistency penalty.',
        trajectory_storage='RAM plus fsynced per-step files; full arrays saved with exact ordinary-file readback, no writable mmap')
    tracks=[]
    if a.ground:
        m['scene']='vertical_cloth_ground'
        m['controlled_change']=dict(obstacle='Vertical plate replaced by fixed 3 x 3 x 0.05 m ground, top z=0',
            cloth='Unchanged vertical cloth',initial_velocity='Unchanged world-space vectors',
            reference_assets_sha256=reference['assets_sha256'])
    if a.horizontal_cloth:
        m['scene']='horizontal_cloth_vertical_plate'
        m['controlled_change']=dict(cloth_orientation='horizontal XY at z=0.1 m',plate='unchanged vertical',
            initial_velocity='unchanged world-space vectors',reference_assets_sha256=reference['assets_sha256'])
    if a.no_contact:
        m['controlled_change']=dict(withCollision_before=True,withCollision_after=False)
        m['scope']='All levels freshly simulated with all contact disabled; plate retained and fixed. Intersections permitted. VelPro, elasticity, strain limiting and native stopping retained.'
    if a.reuse_l0:
        shutil.copytree(baseline/'L0',out/'L0')
        # Verify every copied file, including the unchanged native solver logs.
        for source in (baseline/'L0').rglob('*'):
            if source.is_file():assert digest(source)==digest(out/'L0'/source.relative_to(baseline/'L0'))
        m['levels']=[copy.deepcopy(parent)]
        m.update(simulated_levels=[1,2],imported_levels=[0],current_level=1,
            imported_l0=dict(run=str(baseline),run_sha256=digest(baseline/'run.json'),
                positions_sha256=parent['positions_sha256'],all_copied_files_hash_verified=True),
            controlled_change=dict(tolerance_before=reference['tolerance_by_level'],tolerance_after=tolerances),
            scope='Exact imported L0; fresh L1 and L2, with L2 driven by the new L1. Native stopping, no coarse preview, zero consistency penalty.')
        tracks.append(np.load(out/'L0/positions.npy'))
    (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes());write_json(out/'run.json',m)
    sys.argv=['cipc_plate_friction_control'];os.chdir(out);(out/'output').mkdir()
    for k in range(3):obj(assets/f'cloth_{k}.obj',h.rests[k],h.faces[k])
    obj(assets/'obstacle.obj',bv,bf)
    args=argparse.Namespace(**material)
    fine=make_scene(J,D,out/'proxy',assets/'cloth_2.obj',None,args,proxy=True)
    target_kappa=None
    if a.horizontal_cloth or a.ground:
        target_kappa=reference['collision_stiffness_control']['target_kappa']
        m['collision_stiffness_control']=dict(target_kappa=target_kappa,source='Unchanged from contact reference',require_unchanged_each_step=True)
        write_json(out/'run.json',m)
    if a.no_contact:
        target_kappa=reference.get('collision_stiffness_control',{}).get('target_kappa')
    if a.match_l0_kappa:
        assert tolerances==reference['tolerance_by_level']=={'0':1e-4,'1':1e-4,'2':1e-4}
        # Reconstruct only the native L0 initialization to avoid rounding its printed kappa.
        probe=make_scene(J,D,out/'l0_kappa_initialization',assets/'cloth_0.obj',assets/'obstacle.obj',args)
        target_kappa=[float(probe.kappa[i]) for i in range(3)]
        evidence=baseline/'collision_stiffness_audit.json'
        audit=json.loads(evidence.read_text())
        l0=next(r for r in audit['levels'] if r['level']==0)
        assert abs(target_kappa[0]-l0['kappa'])<1e-5
        assert abs(target_kappa[1]-l0['kappa_cap'])<1e-3
        m['collision_stiffness_control']=dict(target_kappa=target_kappa,
            source='Exact native L0 initialization, no L0 time integration',
            reference_audit_sha256=digest(evidence),require_unchanged_each_step=True)
        m['controlled_change']=dict(collision_kappa='L1 and L2 initialized to exact L0 kappa and cap')
        write_json(out/'run.json',m)
        del probe
    start=time.perf_counter();x=ox=r=root=None
    try:
        for level in ([1,2] if a.reuse_l0 else range(3)):
            args.tolerance=tolerances[str(level)]
            root=out/f'L{level}';root.mkdir();(root/'frames').mkdir();rest=h.rests[level];n=len(rest)
            # Keep the same native initialization (including thickness), then disable only contact.
            scene_args=copy.copy(args)
            if a.no_contact:scene_args.no_contact=False
            sim=make_scene(J,D,root/'raw',assets/f'cloth_{level}.obj',assets/'obstacle.obj',scene_args);sim.MDBC_tmax=-1
            if a.no_contact:sim.withCollision=False
            assert bool(sim.withCollision)==(not material['no_contact'])
            default_kappa=[float(sim.kappa[i]) for i in range(3)]
            if target_kappa is not None:sim.kappa=J.Vector3d(*target_kappa)
            applied_kappa=[float(sim.kappa[i]) for i in range(3)]
            if target_kappa is not None:assert applied_kappa==target_kappa
            assert sim.mu==a.friction
            velroot=out/f'initial_velocity_L{level}';velroot.mkdir()
            world=np.vstack((rest,bv));wf=np.vstack((h.faces[level],bf+n));vel=np.vstack((initials[level],np.zeros_like(bv)))
            obj(velroot/'0.obj',world-dt*vel,wf);obj(velroot/'1.obj',world,wf);sim.load_velocity(str(velroot),1,dt)
            np.testing.assert_allclose(J.pd_velocity(sim.nodeAttr),vel,rtol=0,atol=1e-12)
            np.testing.assert_allclose(J.pd_positions(sim.X),world,rtol=0,atol=1e-12)
            proxy=NativeProxy(h.to_finest[level],lambda y,hstep,o,spd:J.pd_shell(fine,y,hstep,o,spd))
            hook=J.PDHook(sim.X,n,proxy,max_newton);hook.configure_preview(level,2,0.)
            x=np.empty((a.steps+1,n,3));ox=np.empty((a.steps+1,len(bv),3));x[0]=rest;ox[0]=bv;tracks.append(x)
            r=dict(level=level,vertices=n,triangles=len(h.faces[level]),completed=False,completed_steps=0,steps=[],
                   method='velpro',preview_gamma=0.,tolerance=args.tolerance,friction=args.friction,
                   default_collision_kappa=default_kappa,initial_collision_kappa=applied_kappa,
                   with_collision=bool(sim.withCollision))
            if level:r.update(parent_level=level-1,parent_positions_sha256=m['levels'][level-1]['positions_sha256'])
            m['levels'].append(r);m.update(status='running',current_level=level);write_json(out/'run.json',m)
            for step in range(1,a.steps+1):
                if (out/'STOP').exists():raise InterruptedError('STOP requested')
                assert sim.mu==a.friction
                assert bool(sim.withCollision)==(not material['no_contact'])
                kappa_before=[float(sim.kappa[i]) for i in range(3)]
                if target_kappa is not None:assert kappa_before==target_kappa
                before_x=np.asarray(J.pd_positions(sim.X)).copy()
                prediction=predict('velpro',level,step-1,tracks,h.adjacent,dt,initials)
                if level:
                    delta=tracks[level-1][step-1]-tracks[level-1][step-2] if step>1 else dt*initials[level-1]
                    expected=x[step-1]+h.adjacent[level-1].U@delta
                else:expected=2*x[step-1]-x[step-2] if step>1 else rest+dt*initials[0]
                prediction_error=float(np.max(np.abs(prediction-expected)));assert prediction_error<1e-12
                hook.set_prediction(prediction);assert np.array_equal(before_x,J.pd_positions(sim.X))
                residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
                r.update(attempting_step=step,attempting_since_unix=time.time());write_json(out/'run.json',m)
                before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(dt)
                kappa_after=[float(sim.kappa[i]) for i in range(3)]
                if target_kappa is not None:assert kappa_after==target_kappa,'Collision kappa changed during solve'
                pos=np.asarray(J.pd_positions(sim.X)).copy();error=float(np.max(np.abs(pos[n:]-bv)));preview=dict(hook.preview_info())
                if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or error>1e-12 or preview['stopped']:
                    raise RuntimeError(f'Invalid level {level} step {step}: plate={error}, preview={preview}')
                x[step]=pos[:n];ox[step]=pos[n:]
                frame=root/'frames'/f'{step:04d}.npy';frame_sha=save_array(frame,pos)
                r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                    obstacle_error=error,converged=True,preview_stop=False,accepted_by='native_stopping',
                    collision_kappa_before=kappa_before,collision_kappa_after=kappa_after,
                    with_collision=bool(sim.withCollision),
                    prediction_check_max_abs=prediction_error,current_position_unchanged_by_prediction=True,frame_sha256=frame_sha,
                    **residual_diagnostics(residual,offset,args.tolerance)))
                r.update(completed_steps=step,attempting_step=None);m['wall_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)
                print(f'FRICTION_CONTROL L{level} {step}/{a.steps} mu={sim.mu}',flush=True)
            r['positions_sha256']=save_array(root/'positions.npy',x)
            r['obstacle_positions_sha256']=save_array(root/'obstacle_positions.npy',ox)
            r.update(completed=True,proxy_evaluations=proxy.calls);write_json(out/'run.json',m);del hook
        m.update(completed=True,status='completed')
    except BaseException as exc:
        m.update(status='failed',error=repr(exc))
        if r is not None and not r['completed']:
            save_array(root/'positions.npy',x[:r['completed_steps']+1]);save_array(root/'obstacle_positions.npy',ox[:r['completed_steps']+1])
        raise
    finally:
        m['wall_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)


if __name__=='__main__':main()
