"""Run actual native C-IPC integration regressions in isolated subprocesses."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.sparse import save_npz
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cloth.mesh import grid, prolongation


def fixture(root, curved=False):
    root.mkdir(parents=True)
    meshes=[grid(n) for n in (2,4,8)]
    for k,m in enumerate(meshes):
        x=np.column_stack((.1*m.uv,np.full(len(m.uv),.02)))
        if curved:x[:,2]+=.001*np.sin(np.pi*m.uv[:,0])*np.sin(np.pi*m.uv[:,1])
        np.savez(root/f'mesh_{k}.npz',vertices=x,faces=m.faces)
        if k:save_npz(root/f'map_{k-1}_{k}.npz',prolongation(meshes[k-1],m))
    # Large fixed plane, represented by ordinary native triangles (Z up).
    np.savez(root/'bunny.npz',vertices=[[-1.,-1.,0],[1.,-1.,0],[1.,1.,0],[-1.,1.,0]],faces=[[0,1,2],[0,2,3]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    a=p.parse_args();out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    fixture(out/'flat');fixture(out/'curved',True)
    results=[]
    def execute(name,method,levels,steps,asset='flat',extra=()):
        target=out/name
        command=[sys.executable,str(ROOT/'scripts/cipc_run_pd.py'),'--assets',str(out/asset),
                 '--output',str(target),'--method',method,'--levels',str(levels),'--steps',str(steps),
                 '--source',str(a.source),'--build',str(a.build),'--threads','2',*extra]
        with (out/f'{name}.log').open('w') as log:
            r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=300)
        if r.returncode:raise RuntimeError(f'{name} failed: see {out/name}.log')
        m=json.loads((target/'run.json').read_text())
        if not m['completed']:raise RuntimeError(f'{name} incomplete')
        results.append(dict(name=name,levels=levels,steps=steps,wall_seconds=m['wall_seconds']))
        print(f'VERIFIED {name}',flush=True)
        return [np.load(target/f'L{k}/positions.npy') for k in range(levels)]
    try:
        direct=execute('identity_direct','direct',1,4,extra=['--no-contact','--pin-left'])
        identity=execute('identity_pd','semi',1,4,extra=['--no-contact','--pin-left'])
        identity_error=float(np.max(np.abs(direct[0]-identity[0])))
        if identity_error>1e-9:raise AssertionError(f'Identity proxy differs from native Direct: {identity_error}')
        free_errors={}
        for method in ('semi','full','velpro'):
            tracks=execute(f'free_{method}',method,3,4,extra=['--no-contact'])
            errors=[]
            for x in tracks:
                t=np.arange(len(x));expected=x[0,None].repeat(len(x),axis=0)
                expected[:,:,2]-=(.5*9.81*.01**2*t*(t+1))[:,None]
                errors.append(float(np.max(np.abs(x-expected))))
            if max(errors)>1e-9:raise AssertionError(f'Gravity/transfer regression: {method} {errors}')
            free_errors[method]=errors
        execute('curved_semi','semi',3,4,asset='curved',extra=['--no-contact','--pin-left'])
        contact=execute('contact_semi','semi',2,12)
        counters=[np.loadtxt(out/f'contact_semi/L{k}/raw/counter.txt',ndmin=2) for k in range(2)]
        if not all(np.any(c[:,1]>0) for c in counters):raise AssertionError('Contact test never reached contact')
        if any(x[:,:,2].min()<=0 for x in contact):raise AssertionError('Ground penetration in accepted vertices')
        audit=dict(passed=True,runs=results,identity_max_error=identity_error,freefall_max_errors=free_errors,
                   scope='Native identity, three-level predictors, nonzero PSQ offsets, pinned cloth and active contact; not full paper-scene validation')
    except BaseException as exc:
        (out/'validation.json').write_text(json.dumps(dict(passed=False,error=repr(exc),runs=results),indent=2))
        raise
    (out/'validation.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':main()
