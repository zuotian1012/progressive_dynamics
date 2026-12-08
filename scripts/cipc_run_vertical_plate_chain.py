"""Rerun vertical-plate L1 then L2 with VelPro, importing the completed L0."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from cipc_run_pd import ROOT, load_native, make_scene, obj
from atomic_json import write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_parent(parent):
    import numpy as np
    from cipc_pd import load_hierarchy
    pm=json.loads((parent/'run.json').read_text())
    if pm.get('scene')!='vertical_plate' or not pm.get('completed') or len(pm['levels'])!=1:
        raise ValueError('A completed vertical-plate L0 parent is required')
    r=pm['levels'][0];steps=pm['parameters']['steps']
    if r['level']!=0 or not r['completed'] or r['completed_steps']!=steps:
        raise ValueError('Parent L0 is incomplete')
    for name,sha in pm['assets_sha256'].items():
        if digest(parent/'assets'/name)!=sha:raise ValueError(f'Parent asset changed: {name}')
    for name in ('positions','obstacle_positions'):
        if digest(parent/f'L0/{name}.npy')!=r[name+'_sha256']:raise ValueError(f'Changed parent {name}')
    for name in ('scripts/cipc_pd.py','scripts/cipc_run_pd.py','scripts/cipc_run_vertical_plate.py',
                 'progressive/integrators.py','progressive/prolongation.py'):
        expected=next(v for k,v in pm['sources_sha256'].items() if k.endswith('/'+name))
        if digest(ROOT/name)!=expected:raise ValueError(f'Parent implementation changed: {name}')
    if digest(parent/'runner_snapshot.py')!=digest(ROOT/'scripts/cipc_run_vertical_plate.py'):
        raise ValueError('Parent runner snapshot mismatch')
    audit=json.loads((parent/'audit.json').read_text())
    if not audit.get('completed') or not audit.get('saved_state_passed') or audit['frames']!=steps+1:
        raise ValueError('Complete parent saved-state audit required')
    h=load_hierarchy(parent/'assets',3)
    x=np.load(parent/'L0/positions.npy',mmap_mode='r')
    if x.shape!=(steps+1,len(h.rests[0]),3) or not np.isfinite(x).all():raise ValueError('Invalid parent positions')
    np.testing.assert_array_equal(x[0],h.rests[0])
    ob=np.load(parent/'assets/obstacle.npz')['vertices']
    ox=np.load(parent/'L0/obstacle_positions.npy',mmap_mode='r')
    if not np.array_equal(ox,np.broadcast_to(ob,ox.shape)):raise ValueError('Parent plate moved')
    initials=[np.load(parent/f'assets/initial_velocity_{k}.npy') for k in range(3)]
    np.testing.assert_allclose(h.adjacent[0].position(h.rests[0]),h.rests[1],rtol=0,atol=1e-12)
    np.testing.assert_allclose(h.adjacent[0].U@initials[0],initials[1],rtol=0,atol=1e-12)
    return pm,audit,h,initials


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--tolerance',type=float,default=1e-3)
    p.add_argument('--steps',type=int,default=None,help='Short-run validation only; default inherits full parent duration')
    opts=p.parse_args()
    if not opts.validate_only and opts.output is None:p.error('--output required for simulation')
    parent=opts.parent.resolve();header=json.loads((parent/'run.json').read_text());a=argparse.Namespace(**header['parameters'])
    os.environ.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false')
    pm,paudit,h,initials=verify_parent(parent)
    if not 0 < opts.tolerance < 1: p.error('Invalid tolerance')
    if opts.steps is not None:
        if not 1 <= opts.steps <= a.steps: p.error('Invalid step count')
        a.steps=opts.steps
    import numpy as np
    from cipc_pd import NativeProxy,residual_diagnostics
    from progressive.integrators import predict
    parent_x=np.load(parent/'L0/positions.npy',mmap_mode='r')
    for level in (1,2):
        np.testing.assert_allclose(h.adjacent[level-1].position(h.rests[level-1]),h.rests[level],rtol=0,atol=1e-12)
        np.testing.assert_allclose(h.adjacent[level-1].U@initials[level-1],initials[level],rtol=0,atol=1e-12)
        first=predict('velpro',level,0,[r[None] for r in h.rests],h.adjacent,a.dt,initials)
        np.testing.assert_allclose(first,h.rests[level]+a.dt*initials[level],rtol=0,atol=1e-12)
    if opts.validate_only:
        print(json.dumps(dict(parent_verified=True,vertices=[len(x) for x in h.rests],
            initial_position_and_velocity_mapping_verified=True,nonzero_first_prediction_verified=True,
            inherited_parent_ccd_flagged_steps=len(paudit['ccd_limited_steps']))));return
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    if digest(J.__file__)!=pm['binary_sha256']:raise ValueError('Native binary differs from parent')
    out=opts.output.resolve();out.mkdir(parents=True,exist_ok=False);assets=out/'assets'
    shutil.copytree(parent/'assets',assets);(out/'L0/raw').mkdir(parents=True)
    for name in ('positions.npy','obstacle_positions.npy','raw/counter.txt','raw/residual.txt'):
        shutil.copy2(parent/'L0'/name,out/'L0'/name)
    for name in ('run.json','audit.json','interpolation_audit.json'):
        shutil.copy2(parent/name,out/('parent_'+name))
    (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    sources=[Path(__file__),ROOT/'scripts/cipc_run_pd.py',ROOT/'scripts/cipc_pd.py',
             ROOT/'progressive/integrators.py',ROOT/'progressive/prolongation.py']
    m=json.loads(json.dumps(pm));m.pop('wall_seconds',None)
    m.update(completed=False,status='initializing',method='velpro',simulated_levels=[1,2],imported_levels=[0],
        requested_levels=[1,2],runner_file=Path(__file__).name,
        parent=dict(path=str(parent),run_sha256=digest(parent/'run.json'),positions_sha256=digest(parent/'L0/positions.npy'),
                    audit_sha256=digest(parent/'audit.json'),ccd_flagged_steps=len(paudit['ccd_limited_steps'])),
        sources_sha256={str(f):digest(f) for f in sources},
        scope='L1 then L2 VelPro, restarted from frame zero; original L0 imported')
    m['parameters']['steps']=a.steps
    m['material']['tolerance']=opts.tolerance
    m['imported_L0_tolerance']=pm['material']['tolerance']
    m['tolerance_by_level']={'0':pm['material']['tolerance'],'1':opts.tolerance,'2':opts.tolerance}
    m['levels'][0]['imported_from']=str(parent/'L0')
    for name,sha in m['assets_sha256'].items():
        if digest(assets/name)!=sha:raise ValueError('Copied assets mismatch')
    if digest(out/'L0/positions.npy')!=pm['levels'][0]['positions_sha256']:raise ValueError('Copied L0 mismatch')
    ob=np.load(assets/'obstacle.npz');bv,bf=ob['vertices'],ob['faces']
    args=argparse.Namespace(**m['material']);sys.argv=['vertical_plate_velpro'];os.chdir(out);(out/'output').mkdir()
    # Re-export from the verified NPZ arrays rather than trust auxiliary OBJ files.
    for k in range(3):obj(assets/f'cloth_{k}.obj',h.rests[k],h.faces[k])
    obj(assets/'obstacle.obj',bv,bf)
    fine=make_scene(J,D,out/'proxy',assets/'cloth_2.obj',None,args,proxy=True)
    tracks=[parent_x]
    start=time.perf_counter()
    try:
        for level in (1,2):
            root=out/f'L{level}';root.mkdir();rest=h.rests[level];n=len(rest)
            sim=make_scene(J,D,root/'raw',assets/f'cloth_{level}.obj',assets/'obstacle.obj',args);sim.MDBC_tmax=-1
            velroot=out/f'initial_velocity_L{level}';velroot.mkdir();world=np.vstack((rest,bv))
            wf=np.vstack((h.faces[level],bf+n));vel=np.vstack((initials[level],np.zeros_like(bv)))
            obj(velroot/'0.obj',world-a.dt*vel,wf);obj(velroot/'1.obj',world,wf);sim.load_velocity(str(velroot),1,a.dt)
            np.testing.assert_allclose(J.pd_velocity(sim.nodeAttr),vel,rtol=0,atol=1e-12)
            np.testing.assert_allclose(J.pd_positions(sim.X),world,rtol=0,atol=1e-12)
            proxy=NativeProxy(h.to_finest[level],lambda y,dt,o,spd:J.pd_shell(fine,y,dt,o,spd))
            hook=J.PDHook(sim.X,n,proxy,a.max_newton);hook.configure_preview(level,2,0.)
            x=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,n,3))
            ox=np.lib.format.open_memmap(root/'obstacle_positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,len(bv),3))
            x[:]=np.nan;ox[:]=np.nan;x[0]=rest;ox[0]=bv;x.flush();ox.flush()
            tracks.append(x)
            r=dict(level=level,vertices=n,triangles=len(h.faces[level]),completed=False,completed_steps=0,steps=[],method='velpro',
                parent_level=level-1,parent_positions_sha256=m['levels'][level-1]['positions_sha256'],preview_gamma=0.,
                initial_velocity_verified=True,elastic_mapping=f'PSQ L{level} to L2',tolerance=args.tolerance)
            m['levels'].append(r);m.update(status='running',current_level=level);write_json(out/'run.json',m)
            for step in range(1,a.steps+1):
                if (out/'STOP').exists():raise InterruptedError('STOP requested')
                before_x=np.asarray(J.pd_positions(sim.X)).copy()
                prediction=predict('velpro',level,step-1,tracks,h.adjacent,a.dt,initials)
                delta=tracks[level-1][step-1]-tracks[level-1][step-2] if step>1 else a.dt*initials[level-1]
                expected=x[step-1]+h.adjacent[level-1].U@delta
                prediction_error=float(np.max(np.abs(prediction-expected)))
                if prediction_error>1e-12:raise ValueError('VelPro prediction mismatch')
                hook.set_prediction(prediction)
                if not np.array_equal(before_x,J.pd_positions(sim.X)):raise ValueError('Prediction changed current positions')
                residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
                r.update(attempting_step=step,attempting_since_utc=datetime.now(timezone.utc).isoformat());write_json(out/'run.json',m)
                before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(a.dt)
                pos=np.asarray(J.pd_positions(sim.X));err=float(np.max(np.abs(pos[n:]-bv)));preview=dict(hook.preview_info())
                if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or err>1e-12 or preview['stopped']:
                    raise RuntimeError(f'Invalid L{level} step {step}: plate error {err}, preview {preview}')
                x[step]=pos[:n];ox[step]=pos[n:];x.flush();ox.flush()
                r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                    obstacle_error=err,converged=True,preview_stop=False,accepted_by='native_stopping',
                    prediction_check_max_abs=prediction_error,current_position_unchanged_by_prediction=True,
                    **residual_diagnostics(residual,offset,args.tolerance)))
                r.update(completed_steps=step,attempting_step=None,attempting_since_utc=None,proxy_evaluations=proxy.calls)
                m['continuation_wall_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)
                if step%5==0:print(f'PLATE VELPRO L{level} {step}/{a.steps}, wall {m["continuation_wall_seconds"]:.1f}s',flush=True)
            r['completed']=True
            for name in ('positions','obstacle_positions'):r[name+'_sha256']=digest(root/f'{name}.npy')
            del hook
            write_json(out/'run.json',m)
        if digest(parent/'L0/positions.npy')!=m['parent']['positions_sha256'] or digest(parent/'run.json')!=m['parent']['run_sha256']:
            raise ValueError('Original parent changed during continuation')
        m.update(completed=True,status='completed')
    except BaseException as e:m.update(status='failed',error=repr(e));raise
    finally:
        m['continuation_wall_seconds']=time.perf_counter()-start
        write_json(out/'run.json',m)


if __name__=='__main__':main()
