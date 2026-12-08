"""Compare CIPC collision stiffness using exactly the same frictionless L0 trajectory."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cipc_run_plate_friction_control import digest


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve()
    m=json.loads((run/'run.json').read_text())
    # Stored paths originate in WSL; resolve the sibling reference on either OS.
    old=run.parent/Path(m['reference_run'].replace('\\','/')).name
    om=json.loads((old/'run.json').read_text())
    assert digest(old/'run.json')==m['reference_run_sha256']
    assert m['binary_sha256']==om['binary_sha256']
    assert m['assets_sha256']==om['assets_sha256'] and m['material']==om['material']
    assert m['parameters']==om['parameters']
    assert m['tolerance_by_level']=={'0':1e-4,'1':1e-4,'2':1e-4}
    assert digest(run/'L0/positions.npy')==digest(old/'L0/positions.npy')
    assert m['tolerance_by_level']==om['tolerance_by_level']
    target=m['collision_stiffness_control']['target_kappa']
    for r in m['levels'][1:]:
        assert r['initial_collision_kappa']==target
        assert all(q['collision_kappa_before']==q['collision_kappa_after']==target for q in r['steps'])
    assets=run/'assets';mesh=np.load(assets/'mesh_2.npz');v,f=mesh['vertices'],mesh['faces'];t=v[f]
    area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    w=np.bincount(f.ravel(),weights=np.repeat(area/3,3),minlength=len(v));w/=w.sum()
    U1=load_npz(assets/'map_1_2.npz');U0=U1@load_npz(assets/'map_0_1.npz')
    count=m['parameters']['steps'];dt=m['parameters']['dt'];cases={}
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for label,path,meta in [('level_dependent_kappa',old,om),('uniform_kappa',run,m)]:
        audit=json.loads((path/'control_audit.json').read_text());assert audit['passed']
        for k in range(3):
            r=next(r for r in meta['levels'] if r['level']==k)
            assert r['completed'] and r['completed_steps']==count
            for name in ('positions','obstacle_positions'):
                assert digest(path/f'L{k}/{name}.npy')==r[name+'_sha256']
        tracks=[np.load(path/f'L{k}/positions.npy',mmap_mode='r') for k in range(3)]
        pairs={f'L{i}_L{j}':[] for i,j in [(0,1),(1,2),(0,2)]}
        for step in range(count+1):
            y=[U0@tracks[0][step],U1@tracks[1][step],tracks[2][step]]
            for i,j in [(0,1),(1,2),(0,2)]:
                pairs[f'L{i}_L{j}'].append(float(np.sqrt(w@np.sum((y[j]-y[i])**2,axis=1))*100))
        cases[label]=dict(tolerances=meta['tolerance_by_level'],rms_cm=pairs,
            final_rms_cm={k:v[-1] for k,v in pairs.items()},
            residual_checks={str(r['level']):r['all_last_three_residuals_below_tolerance'] for r in audit['levels']},
            solve_seconds={str(r['level']):r['solve_seconds'] for r in audit['levels']})
        for ax,(pair,values) in zip(axes,pairs.items()):
            ax.plot(np.arange(count+1)*dt,values,label=label)
            ax.set(title=pair.replace('_',' vs '),xlabel='Time (s)',ylabel='Material-point RMS (cm)');ax.grid(alpha=.25)
    for ax in axes:ax.legend(fontsize=8)
    fig.suptitle('CIPC VelPro collision stiffness control | Identical L0, friction=0, dt=0.01 s')
    fig.tight_layout();fig.savefig(run/'stiffness_comparison.png',dpi=160);plt.close(fig)
    change={k:100*(cases['uniform_kappa']['final_rms_cm'][k]/v-1)
            for k,v in cases['level_dependent_kappa']['final_rms_cm'].items()}
    result=dict(duration_s=count*dt,identical_l0=True,target_collision_kappa=target,all_simulated_steps_kappa_verified=True,cases=cases,final_relative_change_percent=change,
        metric='Rest-area-weighted Euclidean material-point RMS on common L2 grid; no rigid alignment',
        scope='One trajectory pair; native stopping retained, actual residual checks reported separately.')
    (run/'stiffness_comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(final_rms_cm={k:v['final_rms_cm'] for k,v in cases.items()},change_percent=change),indent=2))


if __name__=='__main__':main()
