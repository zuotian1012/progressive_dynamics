"""Continue an audited ring L0 using adjacent-level VelPro on native C-IPC."""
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
from cipc_run_ring import target
from atomic_json import write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_parent(path, binary_hash=None):
    import numpy as np
    path=Path(path)
    m=json.loads((path/'run.json').read_text())
    if m.get('scene')!='ring' or not m.get('completed') or len(m['levels'])!=1:
        raise ValueError('A complete L0-only ring parent is required')
    r=m['levels'][0];a=m['parameters']
    if r['level']!=0 or not r['completed'] or r['completed_steps']!=a['steps']:
        raise ValueError('Parent L0 is incomplete')
    if binary_hash is not None and m['binary_sha256']!=binary_hash:
        raise ValueError('Parent binary differs from current binary')
    for name,h in m['assets_sha256'].items():
        if digest(path/'assets'/name)!=h:raise ValueError(f'Parent asset changed: {name}')
    for name in ('positions','obstacle_positions'):
        if digest(path/f'L0/{name}.npy')!=r[name+'_sha256']:
            raise ValueError(f'Parent {name} changed')
    x=np.load(path/'L0/positions.npy',mmap_mode='r')
    if x.shape!=(a['steps']+1,r['vertices'],3) or not np.isfinite(x).all():
        raise ValueError('Invalid parent trajectory shape or values')
    with np.load(path/'assets/mesh_0.npz') as mesh:
        if not np.array_equal(x[0],mesh['vertices']):raise ValueError('Parent initial state mismatch')
    audit=json.loads((path/'audit.json').read_text())
    if not audit.get('completed') or not audit.get('saved_state_passed'):
        raise ValueError('Parent saved-state audit did not pass')
    # Preserve the known straight-frame CCD warnings; do not relabel them as passing.
    return m,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start-level',type=int,default=1)
    p.add_argument('--max-level',type=int,default=2)
    opts=p.parse_args()
    if not 1<=opts.start_level<=opts.max_level<=2:p.error('Require 1 <= start <= max <= 2')
    parent=opts.parent.resolve();out=opts.output.resolve()
    # Set thread pools before parent verification imports NumPy/SciPy.
    parent_header=json.loads((parent/'run.json').read_text())
    a=argparse.Namespace(**parent_header['parameters'])
    os.environ.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false')
    pm,paudit=verify_parent(parent)
    import numpy as np
    from cipc_pd import NativeProxy,load_hierarchy,residual_diagnostics
    from progressive.integrators import predict
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    if digest(J.__file__)!=pm['binary_sha256']:raise ValueError('Parent native binary mismatch')
    for name in ('scripts/cipc_pd.py','scripts/cipc_run_pd.py','scripts/cipc_run_ring.py','progressive/integrators.py'):
        expected=next(v for k,v in pm['sources_sha256'].items() if k.endswith('/'+name))
        if digest(ROOT/name)!=expected:raise ValueError(f'Parent implementation changed: {name}')
    sources={str(f):digest(f) for f in [Path(__file__),ROOT/'scripts/cipc_run_ring.py',ROOT/'scripts/cipc_run_pd.py',
                                      ROOT/'scripts/cipc_pd.py',ROOT/'progressive/integrators.py']}
    if opts.start_level==1:
        out.mkdir(parents=True,exist_ok=False)
        shutil.copytree(parent/'assets',out/'assets')
        (out/'L0/raw').mkdir(parents=True)
        for name in ('positions.npy','obstacle_positions.npy','raw/counter.txt','raw/residual.txt'):
            shutil.copy2(parent/'L0'/name,out/'L0'/name)
        shutil.copy2(parent/'run.json',out/'parent_run_snapshot.json')
        shutil.copy2(parent/'audit.json',out/'parent_audit_snapshot.json')
        m=json.loads(json.dumps(pm))
        m.update(completed=False,status='initializing',method='velpro',simulated_levels=[0],
            continued_levels=[],scope='Imported L0; adjacent L0-to-L1-to-L2 VelPro with current-level positions retained.',
            parent=dict(path=str(parent),run_sha256=digest(parent/'run.json'),
                        positions_sha256=pm['levels'][0]['positions_sha256'],
                        straight_frame_ccd_flagged_steps=len(paudit.get('ccd_limited_steps',[]))),
            sources_sha256=sources)
        m['levels'][0]['imported_from']=str(parent/'L0')
        (out/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    else:
        m=json.loads((out/'run.json').read_text())
        if m['method']!='velpro' or m['parent']['run_sha256']!=digest(parent/'run.json') or m['sources_sha256']!=sources:
            raise ValueError('Continuation provenance changed')
        if len(m['levels'])!=opts.start_level or not all(r['completed'] for r in m['levels']):
            raise ValueError('Only resume after fully completed levels')
    assets=out/'assets'
    for name,h in m['assets_sha256'].items():
        if digest(assets/name)!=h:raise ValueError(f'Copied asset changed: {name}')
    h=load_hierarchy(assets,3)
    tracks=[]
    for k in range(opts.start_level):
        for name in ('positions','obstacle_positions'):
            if digest(out/f'L{k}/{name}.npy')!=m['levels'][k][name+'_sha256']:
                raise ValueError('Completed level trajectory changed')
        tracks.append(np.load(out/f'L{k}/positions.npy',mmap_mode='r'))
    ob=np.load(assets/'obstacle.npz');bv,bf=ob['vertices'],ob['faces']
    args=argparse.Namespace(**m['material'])
    sys.argv=['ring_velpro'];os.chdir(out);(out/'output').mkdir(exist_ok=True)
    fine=make_scene(J,D,out/'proxy',assets/'cloth_2.obj',None,args,proxy=True)
    initials=[np.zeros_like(rest) for rest in h.rests]
    hook=None;start=time.perf_counter()
    try:
        for k in range(opts.start_level,opts.max_level+1):
            root=out/f'L{k}';root.mkdir();rest=h.rests[k];faces=h.faces[k];n=len(rest)
            with np.load(assets/f'mesh_{k}.npz') as mesh:pins=mesh['pins']
            if not np.allclose(h.adjacent[k-1].position(h.rests[k-1]),rest,atol=1e-12,rtol=0):
                raise ValueError('Initial adjacent level geometry mismatch')
            sim=make_scene(J,D,root/'raw',assets/f'cloth_{k}.obj',assets/'obstacle.obj',args)
            z=J.Vector3d(0,0,0);axis=J.Vector3d(1,0,0)
            lo=.5-a.grip_width/1.2-1e-8;hi=.5+a.grip_width/1.2+1e-8
            sim.set_DBC_with_range(J.Vector3d(lo,lo,-1),J.Vector3d(hi,hi,2),z,z,axis,0,J.Vector4i(0,0,n,-1))
            sim.MDBC_tmax=-1
            proxy=NativeProxy(h.to_finest[k],lambda y,dt,o,spd:J.pd_shell(fine,y,dt,o,spd))
            hook=J.PDHook(sim.X,n,proxy,a.max_newton);hook.configure_preview(k,2,0.)
            x=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,n,3))
            ox=np.lib.format.open_memmap(root/'obstacle_positions.npy',mode='w+',dtype=np.float64,shape=(a.steps+1,len(bv),3))
            x[:]=np.nan;ox[:]=np.nan;x[0]=rest;ox[0]=bv;x.flush();ox.flush();tracks.append(x)
            r=dict(level=k,vertices=n,completed=False,completed_steps=0,pins=pins.tolist(),steps=[],method='velpro',
                   parent_level=k-1,parent_positions_sha256=digest(out/f'L{k-1}/positions.npy'),
                   elastic_mapping='identity' if k==2 else 'PSQ to L2',preview_gamma=0.)
            m['levels'].append(r);m['simulated_levels'].append(k);m['status']='running';m['current_level']=k
            write_json(out/'run.json',m)
            world_faces=np.vstack((faces,bf+n))
            for step in range(1,a.steps+1):
                if (out/'STOP').exists():raise InterruptedError('STOP requested')
                wanted=target(rest,step*a.dt,a.pull_duration,a.travel)
                obj(root/'target.obj',np.vstack((wanted,bv)),world_faces)
                before_x=np.asarray(J.pd_positions(sim.X)).copy()
                J.FEM.Load_Dirichlet(str(root/'target.obj'),0,z,sim.DBC)
                prediction=predict('velpro',k,step-1,tracks,h.adjacent,a.dt,initials)
                delta=tracks[k-1][step-1]-tracks[k-1][step-2] if step>1 else np.zeros_like(h.rests[k-1])
                expected=x[step-1]+h.adjacent[k-1].U@delta
                prediction_error=float(np.max(np.abs(prediction-expected)))
                if prediction_error>1e-12:raise ValueError('VelPro prediction mismatch')
                hook.set_prediction(prediction)
                if not np.array_equal(before_x,J.pd_positions(sim.X)):raise RuntimeError('Target/prediction teleported current positions')
                residual=root/'raw/residual.txt';offset=residual.stat().st_size if residual.exists() else 0
                r.update(attempting_step=step,attempting_since_utc=datetime.now(timezone.utc).isoformat())
                write_json(out/'run.json',m)
                before=sim.PNIterCount;tick=time.perf_counter();sim.current_frame=step;sim.advance_one_time_step(a.dt)
                pos=np.asarray(J.pd_positions(sim.X));err=float(np.max(np.abs(pos[pins]-wanted[pins])))
                obstacle_error=float(np.max(np.abs(pos[n:]-bv)))
                if J.Get_Parameter('Terminate',False) or not np.isfinite(pos).all() or err>1e-4 or obstacle_error>1e-8:
                    raise RuntimeError(f'Invalid L{k} step {step}: grip {err}, ring {obstacle_error}')
                x[step]=pos[:n];ox[step]=pos[n:];x.flush();ox.flush()
                r['steps'].append(dict(step=step,seconds=time.perf_counter()-tick,newton_iterations=sim.PNIterCount-before,
                    boundary_error=err,obstacle_error=obstacle_error,converged=True,preview_stop=False,
                    accepted_by='native_stopping',prediction_check_max_abs=prediction_error,
                    **residual_diagnostics(residual,offset,a.tolerance)))
                r.update(completed_steps=step,attempting_step=None,attempting_since_utc=None,proxy_evaluations=proxy.calls)
                m['continuation_wall_seconds']=time.perf_counter()-start;write_json(out/'run.json',m)
                if step%5==0:print(f'RING VELPRO L{k} {step}/{a.steps}, wall {m["continuation_wall_seconds"]:.1f}s',flush=True)
            r['completed']=True
            for name in ('positions','obstacle_positions'):r[name+'_sha256']=digest(root/f'{name}.npy')
            m['continued_levels'].append(k);write_json(out/'run.json',m)
            del hook;hook=None
        m.update(completed=opts.max_level==2,status='completed' if opts.max_level==2 else 'level_ready')
    except BaseException as e:
        m.update(status='failed',error=repr(e));raise
    finally:
        write_json(out/'run.json',m)


if __name__=='__main__':main()
