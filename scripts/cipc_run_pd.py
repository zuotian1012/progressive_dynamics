"""Run Direct, PD semi-diagonal, or PD++ on the patched native C-IPC backend.

CPU reference implementation. Native contact, strain barrier, Newton and line
search; native fine-shell elasticity restricted through PSQ. Native stopping
logic is preserved, including its tiny-line-search termination branch.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save_json(path, state):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def obj(path, x, faces):
    import numpy as np
    with path.open('w') as stream:
        np.savetxt(stream, x, fmt='v %.17g %.17g %.17g')
        np.savetxt(stream, faces+1, fmt='f %d %d %d')


def load_native(source, build):
    provenance=json.loads((build/'pd_build.json').read_text())
    manifest=json.loads((source/'pd_manifest.json').read_text())
    if manifest.get('strict_actual_residual_history',False):
        raise RuntimeError('Use the native-stopping build /opt/cipc-pd, not the retired strict-history variant')
    for name,digest in manifest['derived_sha256'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Native source changed: {name}')
    binary=Path(provenance['binary'])
    if (binary.parent.resolve()!=build.resolve()
            or hashlib.sha256(binary.read_bytes()).hexdigest()!=provenance['binary_sha256']
            or hashlib.sha256((source/'pd_manifest.json').read_bytes()).hexdigest()!=provenance['source_manifest_sha256']):
        raise RuntimeError('PD binary/source provenance mismatch; rebuild with cipc_build_pd.py')
    sys.path.insert(0, str(source/'Python'))
    sys.path.insert(0, str(build))
    import JGSL
    if Path(JGSL.__file__).resolve()!=binary.resolve():
        raise RuntimeError('Loaded a different native module than requested')
    if (getattr(JGSL, 'PD_BRIDGE_VERSION', None) != 2
            or manifest.get('elastic_hessian') != 'current_level_native_projected'
            or getattr(JGSL, 'PD_ELASTIC_HESSIAN', None) != 'current_level_native_projected'):
        raise RuntimeError('Corrected current-level Hessian build required; use /opt/cipc-pd-hessian-v2')
    # Upstream calls initialize in EVERY scene constructor. This process creates
    # a proxy plus several level scenes, so initialize the native runtime once.
    initialize = JGSL.Kokkos_Initialize
    initialized = False
    def once():
        nonlocal initialized
        if not initialized:
            initialize(); initialized = True
    JGSL.Kokkos_Initialize = once
    import Drivers
    return JGSL, Drivers


def make_scene(J, Drivers, root, cloth, obstacle, args, proxy=False):
    root.mkdir(parents=True, exist_ok=True)
    class Scene(Drivers.FEMDiscreteShellBase):
        def register_logger(self):
            self.output_folder = str(root)+'/'
            (root/'log').mkdir(exist_ok=True)
            J.Set_Parameter('Basic.log_folder', str(root/'log')+'/')
    sim = Scene('double', 3)
    zero, axis = J.Vector3d(0,0,0), J.Vector3d(1,0,0)
    cloth_range = sim.add_shell_3D(str(cloth),zero,zero,axis,0)
    if args.pin_left and not proxy:
        sim.set_DBC_with_range(J.Vector3d(-.01,-.01,-.01),J.Vector3d(.001,1.01,1.01),zero,zero,axis,0,cloth_range)
    if obstacle is not None:
        obstacle_range = sim.add_shell_3D(str(obstacle),zero,zero,axis,0)
        sim.set_DBC_with_range(J.Vector3d(-.1,-.1,-.1),J.Vector3d(1.1,1.1,1.1),zero,zero,axis,0,obstacle_range)
    sim.gravity = J.Vector3d(0,0,-args.gravity)
    sim.dt = sim.frame_dt = args.dt
    sim.PNTol = args.tolerance
    sim.withCollision = not proxy and not args.no_contact
    sim.mu = args.friction
    sim.initialize(args.density,args.young,args.poisson,args.thickness,0)
    sim.s, sim.sHat = J.Vector2d(args.strain_limit,0), J.Vector2d(args.strain_activation,1)
    sim.kappa_s = J.Vector2d(1000,0)
    if sim.withCollision:
        sim.initialize_OIPC(args.contact_distance,args.thickness)
    return sim


def run(args):
    import numpy as np
    from cipc_pd import NativeProxy, load_hierarchy, residual_diagnostics
    from progressive.integrators import predict
    assets, out = args.assets.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {out}')
    hierarchy = load_hierarchy(assets,args.levels)
    J, Drivers = load_native(args.source.resolve(),args.build.resolve())
    out.mkdir(parents=True,exist_ok=True)
    files = list(assets.glob('*.npz'))+list(assets.glob('*.npy'))
    files += [ROOT/'scripts'/name for name in ('cipc_run_pd.py','cipc_pd.py')]
    files += [ROOT/'progressive'/name for name in ('integrators.py','prolongation.py')]
    binary = Path(J.__file__)
    state = dict(backend='native Codim-IPC / JGSL PD bridge v2',method=args.method,
        elastic_hessian='current_level_native_projected',
        completed=False,status='initializing',levels=[],started_utc=datetime.now(timezone.utc).isoformat(),
        parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        source_manifest=json.loads((args.source/'pd_manifest.json').read_text()),
        inputs_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        elastic_model='current-level native shell' if args.method=='direct' else 'native finest shell evaluated at PSQ P(x); frozen U derivatives',
        acceptance='native C-IPC stopping logic; actual residual history is diagnostic only',
        limitations=['CPU reference with Python sparse transfers; not a GPU performance reproduction',
            'No additional paper coarse-preview no-descent termination; native stopping logic is retained',
            'Current-level native mass, contact and strain; cross-level consistency weight is zero',
            'No automatic safe-refinement repair; input rest states must be feasible',
            'Local declared material/scene parameters, not authenticated author scenes'])
    save_json(out/'run.json',state)
    old_cwd = Path.cwd()
    sys.argv = ['cipc_pd']
    os.chdir(out)
    (out/'output').mkdir(exist_ok=True)
    start = time.perf_counter()
    try:
        input_root = out/'inputs'; input_root.mkdir()
        paths = []
        for k,(x,f) in enumerate(zip(hierarchy.rests,hierarchy.faces)):
            path = input_root/f'cloth_{k}.obj'; obj(path,x,f); paths.append(path)
        obstacle = None
        if not args.no_contact and (assets/'bunny.npz').exists():
            with np.load(assets/'bunny.npz') as data:
                obstacle = input_root/'obstacle.obj'; obj(obstacle,data['vertices'],data['faces'])
        fine = None
        if args.method != 'direct':
            fine = make_scene(J,Drivers,out/'proxy',paths[-1],None,args,proxy=True)
        tracks, initials = [], []
        for k,rest in enumerate(hierarchy.rests):
            root=out/f'L{k}'; root.mkdir()
            sim=make_scene(J,Drivers,root/'raw',paths[k],obstacle,args)
            n=len(rest)
            trajectory=np.lib.format.open_memmap(root/'positions.npy',mode='w+',dtype=np.float64,shape=(args.steps+1,n,3))
            trajectory[:]=np.nan; trajectory[0]=J.pd_positions(sim.X)[:n]; trajectory.flush()
            tracks.append(trajectory); initials.append(J.pd_velocity(sim.nodeAttr)[:n])
            hook=None; proxy=None
            if fine is not None:
                proxy=NativeProxy(hierarchy.to_finest[k],lambda y,h,order,spd:J.pd_shell(fine,y,h,order,spd))
                hook=J.PDHook(sim.X,n,proxy,args.max_newton)
            record=dict(level=k,vertices=n,completed=False,completed_steps=0,steps=[])
            state['levels'].append(record); state.update(status='running',current_level=k);save_json(out/'run.json',state)
            sim.write(0)
            obstacle_initial=J.pd_positions(sim.X)[n:].copy()
            fixed_initial=trajectory[0].copy()
            fixed_ids=np.flatnonzero(rest[:,0]<=rest[:,0].min()+.001*np.ptp(rest[:,0])) if args.pin_left else []
            for step in range(args.steps):
                if hook is not None:
                    hook.set_prediction(predict(args.method,k,step,tracks,hierarchy.adjacent,args.dt,initials))
                residual=root/'raw/residual.txt'
                offset=residual.stat().st_size if residual.exists() else 0
                before=sim.PNIterCount; tick=time.perf_counter()
                sim.current_frame=step+1; sim.advance_one_time_step(args.dt)
                diagnostic=residual_diagnostics(residual,offset,args.tolerance)
                if J.Get_Parameter('Terminate',False):
                    raise RuntimeError('Native solver requested termination')
                world=np.asarray(J.pd_positions(sim.X))
                if not np.isfinite(world).all():raise RuntimeError('Nonfinite native state')
                if not np.array_equal(world[n:],obstacle_initial):raise RuntimeError('Fixed obstacle moved')
                if len(fixed_ids) and not np.allclose(world[fixed_ids],fixed_initial[fixed_ids],atol=1e-12,rtol=0):
                    raise RuntimeError('Fixed cloth vertices moved')
                trajectory[step+1]=world[:n]; trajectory.flush()
                sim.write(step+1)
                rec=dict(step=step+1,converged=True,preview_stop=False,
                    newton_iterations=sim.PNIterCount-before,**diagnostic,
                    seconds=time.perf_counter()-tick)
                record['steps'].append(rec);record['completed_steps']=step+1
                state['wall_seconds']=time.perf_counter()-start;save_json(out/'run.json',state)
                print(f'CIPC_PD_ACCEPTED {args.method} L{k} {step+1}/{args.steps}',flush=True)
            record['completed']=True
            if proxy is not None:record['proxy_evaluations']=proxy.calls
            # Destroy hook before its X storage to keep registry and ownership scoped.
            del hook
            save_json(out/'run.json',state)
        state.update(completed=True,status='completed')
    except BaseException as exc:
        state.update(status='failed',error=repr(exc)); raise
    finally:
        state['wall_seconds']=time.perf_counter()-start
        state['finished_utc']=datetime.now(timezone.utc).isoformat()
        save_json(out/'run.json',state);os.chdir(old_cwd)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    p.add_argument('--method',choices=['direct','semi','full','velpro'],default='semi')
    p.add_argument('--levels',type=int,default=2);p.add_argument('--steps',type=int,default=10)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--max-newton',type=int,default=1000)
    p.add_argument('--dt',type=float,default=.01);p.add_argument('--gravity',type=float,default=9.81)
    p.add_argument('--tolerance',type=float,default=1e-4)
    p.add_argument('--young',type=float,default=30000);p.add_argument('--density',type=float,default=200)
    p.add_argument('--poisson',type=float,default=.3);p.add_argument('--thickness',type=float,default=.00007)
    p.add_argument('--friction',type=float,default=.3);p.add_argument('--contact-distance',type=float,default=.001)
    p.add_argument('--strain-limit',type=float,default=1.068);p.add_argument('--strain-activation',type=float,default=1.034)
    p.add_argument('--no-contact',action='store_true');p.add_argument('--pin-left',action='store_true')
    a=p.parse_args()
    if min(a.levels,a.steps,a.threads)<1 or a.max_newton<3 or a.dt<=0 or a.tolerance<=0:
        p.error('Positive levels/steps/threads/dt/tolerance and max-newton >= 3 required')
    if not 1<a.strain_activation<a.strain_limit:p.error('Require 1 < strain activation < strain limit')
    os.environ['OMP_NUM_THREADS']=str(a.threads);os.environ['OPENBLAS_NUM_THREADS']=str(a.threads)
    os.environ['OMP_PROC_BIND']='false'
    run(a)


if __name__=='__main__':main()
