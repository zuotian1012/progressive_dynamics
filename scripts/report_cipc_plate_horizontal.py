"""Compare contact enabled and disabled, with all levels recomputed."""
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
    assert m['material']==om['material']
    assert m['scene']=='horizontal_cloth_vertical_plate'
    for name,sha in om['assets_sha256'].items():
        if not name.startswith(('mesh_', 'cloth_')):assert m['assets_sha256'][name]==sha
    assert m['collision_stiffness_control']['target_kappa']==om['collision_stiffness_control']['target_kappa']
    assert m['parameters']==om['parameters']
    assert m['tolerance_by_level']=={'0':1e-4,'1':1e-4,'2':1e-4}
    assert m['simulated_levels']==[0,1,2] and m['tolerance_by_level']==om['tolerance_by_level']
    assets=run/'assets';mesh=np.load(assets/'mesh_2.npz');v,f=mesh['vertices'],mesh['faces'];t=v[f]
    area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    w=np.bincount(f.ravel(),weights=np.repeat(area/3,3),minlength=len(v));w/=w.sum()
    U1=load_npz(assets/'map_1_2.npz');U0=U1@load_npz(assets/'map_0_1.npz')
    count=m['parameters']['steps'];dt=m['parameters']['dt'];cases={}
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for label,path,meta in [('vertical_cloth',old,om),('horizontal_cloth',run,m)]:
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
            contact_counts={str(r['level']):r['maximum_contacts'] for r in audit['levels']},
            first_contact_time={str(r['level']):r['first_contact_time'] for r in audit['levels']},
            residual_checks={str(r['level']):r['all_last_three_residuals_below_tolerance'] for r in audit['levels']},
            solve_seconds={str(r['level']):r['solve_seconds'] for r in audit['levels']})
        for ax,(pair,values) in zip(axes,pairs.items()):
            ax.plot(np.arange(count+1)*dt,values,label=label)
            ax.set(title=pair.replace('_',' vs '),xlabel='Time (s)',ylabel='Material-point RMS (cm)');ax.grid(alpha=.25)
    for ax in axes:ax.legend(fontsize=8)
    fig.suptitle('CIPC VelPro cloth orientation control | All levels freshly simulated, friction=0, dt=0.01 s')
    fig.tight_layout();fig.savefig(run/'orientation_comparison.png',dpi=160);plt.close(fig)
    change={k:100*(cases['horizontal_cloth']['final_rms_cm'][k]/v-1)
            for k,v in cases['vertical_cloth']['final_rms_cm'].items()}
    result=dict(duration_s=count*dt,identical_world_initial_velocities=True,cases=cases,final_relative_change_percent=change,
        metric='Rest-area-weighted Euclidean material-point RMS on common L2 grid; no rigid alignment',
        scope='Cloth orientation changed; plate unchanged, all contact enabled. Different deformation histories limit causal attribution. Native residual checks reported separately.')
    (run/'orientation_comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(final_rms_cm={k:v['final_rms_cm'] for k,v in cases.items()},change_percent=change),indent=2))


if __name__=='__main__':main()
