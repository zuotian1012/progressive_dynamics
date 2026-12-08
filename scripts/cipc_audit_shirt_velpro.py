"""Independent parent provenance, time indexing and native log audit for VelPro."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import load_npz
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from progressive.prolongation import ShellProlongation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True)
    a=p.parse_args();root=a.run;meta=json.loads((root/'run.json').read_text())
    if not meta['completed'] or meta['method']!='velpro' or meta['level'] not in (2,3):raise ValueError('Require completed VelPro L2/L3')
    level=meta['level'];coarse=level-1
    if meta['parent']['level']!=coarse:raise ValueError('Parent level mismatch')
    for name,digest in meta['parent']['files_sha256'].items():
        if hashlib.sha256((a.parent/name).read_bytes()).hexdigest()!=digest:raise ValueError('Parent changed during run')
    x=np.load(root/'positions.npy',mmap_mode='r');low=np.load(a.parent/'positions.npy',mmap_mode='r')
    mesh=np.load(a.assets/f'mesh_{coarse}.npz');child=np.load(a.assets/f'mesh_{level}.npz')
    U=load_npz(a.assets/f'map_{coarse}_{level}.npz')
    transfer=ShellProlongation(mesh['vertices'],child['vertices'],mesh['faces'],U,np.load(a.assets/f'anchors_{coarse}_{level}.npy'))
    steps=[json.loads(line) for line in (root/'steps.jsonl').read_text().splitlines()]
    if [s['step'] for s in steps]!=list(range(1,meta['steps']+1)):raise ValueError('Incomplete step logs')
    if level==3 and (meta['preview_gamma'] or any(s['preview_stop'] or not s['converged'] for s in steps)):
        raise ValueError('Finest layer must use native convergence without coarse preview')
    rms_errors=[];rms_distance=[];max_distance=[]
    for step,s in enumerate(steps,1):
        if s['parent_velocity_time_index']!=step-1:raise ValueError('Wrong parent time index')
        vp=np.zeros_like(low[0]) if step==1 else (low[step-1]-low[step-2])/meta['dt']
        speed=np.sqrt(np.mean(np.sum((U@vp)**2,axis=1)))
        rms_errors.append(abs(speed-s['injected_rms_speed']))
    if max(rms_errors)>1e-10:raise ValueError('Incorrect injected velocity magnitude')
    for k in range(len(x)):
        distance=np.linalg.norm(x[k]-transfer.position(low[k]),axis=1)
        rms_distance.append(float(np.sqrt(np.mean(distance**2))));max_distance.append(float(distance.max()))
    counters=np.loadtxt(root/'raw/counter.txt',ndmin=2)
    residual=np.loadtxt(root/'raw/residual.txt',ndmin=2)
    if len(counters)!=len(steps) or len(residual)!=sum(s['residual_log_rows'] for s in steps):
        raise ValueError('Counter/residual row counts disagree')
    offset=0
    for i,s in enumerate(steps):
        n=s['residual_log_rows'];group=residual[offset:offset+n];offset+=n
        if int(counters[i,0])!=s['newton_iterations'] or n!=s['newton_iterations']:
            raise ValueError('Native iteration count disagrees')
        # Native log: iteration, mean direction magnitude/h, max/h, energy, RMS/h.
        if s['final_actual_residual']!=group[-1,-1]:raise ValueError('Final residual disagrees')
        if not np.array_equal(group[:,0],np.arange(1,n+1)):raise ValueError('Native iteration numbering disagrees')
    result=dict(completed_steps=len(steps),parent_unchanged=True,parent_velocity_indexing_verified=True,
        maximum_injected_speed_audit_error_m_s=max(rms_errors),native_log_counts_verified=True,
        total_newton_iterations=sum(s['newton_iterations'] for s in steps),
        parent_preview_stopped_steps=meta['parent']['preview_stopped_steps'],
        initial_prolongation_max_error_m=meta['parent']['initial_prolongation_max_error_m'],
        final_parent_prolongation_rms_distance_m=rms_distance[-1],
        final_parent_prolongation_max_distance_m=max_distance[-1],
        maximum_parent_prolongation_rms_distance_m=max(rms_distance),
        parent_prolongation_rms_distance_m=rms_distance,
        parent_comparison_role='Cross-level geometric difference, not an accuracy error bound or Direct reference',
        consistency_weight=0,wall_seconds=meta['wall_seconds'])
    (root/'velpro_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,list)},indent=2))


if __name__=='__main__':main()
