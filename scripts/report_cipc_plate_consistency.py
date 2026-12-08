"""Compare CIPC layers on L2 material coordinates; preserve unresolved integrity flags."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'output/cipc_vertical_plate_velpro_L12_tol1e-3_20261205'


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    meta=json.loads((RUN/'run.json').read_text());assets=RUN/'assets'
    records={r['level']:r for r in meta['levels']}
    diag=json.loads((RUN/'integrity_diagnostic_L2.json').read_text())
    known={k.replace('\\','/'):v['observed_sha256'] for k,v in diag['files'].items()}
    sources={};tracks=[];checks=[]
    for name,sha in meta['assets_sha256'].items():assert digest(assets/name)==sha
    for k in range(3):
        assert records[k]['completed_steps']>=50
        for name in ('positions','obstacle_positions'):
            path=RUN/f'L{k}/{name}.npy';sha=digest(path);expected=records[k][name+'_sha256']
            key=f'L{k}/{name}.npy'
            sources[key]=dict(actual_sha256=sha,recorded_sha256=expected,matched=sha==expected)
            if sha!=expected:assert known.get(key)==sha, 'New, unrecognized integrity discrepancy'
        x=np.load(RUN/f'L{k}/positions.npy',mmap_mode='r')[:51]
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x[0],np.load(assets/f'mesh_{k}.npz')['vertices'])
        tracks.append(x)
        rows=records[k]['steps'][:50]
        checks.append(dict(level=k,tolerance=meta['tolerance_by_level'][str(k)],
            preview_steps=sum(bool(s['preview_stop']) for s in rows),
            all_last_three_residuals_below_tolerance=all(s['three_actual_residuals_below_tolerance'] for s in rows)))
    U1=load_npz(assets/'map_1_2.npz');U0=U1@load_npz(assets/'map_0_1.npz')
    mesh=np.load(assets/'mesh_2.npz');rest=mesh['vertices'];faces=mesh['faces'];tri=rest[faces]
    areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    weights=np.bincount(faces.ravel(),weights=np.repeat(areas/3,3),minlength=len(rest));weights/=weights.sum()
    results={f'L{i}_L{j}':dict(rms_cm=[],maximum_cm=[]) for i,j in ((0,1),(1,2),(0,2))}
    for step in range(51):
        y=[U0@tracks[0][step],U1@tracks[1][step],tracks[2][step]]
        for i,j in ((0,1),(1,2),(0,2)):
            d=np.linalg.norm(y[j]-y[i],axis=1);r=results[f'L{i}_L{j}']
            r['rms_cm'].append(float(np.sqrt(weights@(d*d))*100));r['maximum_cm'].append(float(d.max()*100))
    for pair,r in results.items():
        r.update(final_rms_cm=r['rms_cm'][-1],peak_rms_cm=max(r['rms_cm']),peak_time_s=int(np.argmax(r['rms_cm']))*.01,
                 final_maximum_cm=r['maximum_cm'][-1],verified=pair=='L0_L1')
    gpu=json.loads((ROOT/'output/plate_contact_sensitivity_20261206/sensitivity_report.json').read_text())
    gpu_assets=ROOT/'output/gpu_vertical_plate_log_preview_velpro_20261206/assets'
    for name in ('mesh_0.npz','mesh_1.npz','mesh_2.npz','map_0_1.npz','map_1_2.npz'):
        assert digest(assets/name)==digest(gpu_assets/name)
    result=dict(duration_s=.5,dt=.01,metric=gpu['metric'],sources=sources,checks=checks,pairs=results,
        integrity_note='L2 full-file hashes still differ from original run records. Present contents match the previously documented hashes. No independent prefix checksum exists; all L2-involving metrics remain provisional.',
        gpu_comparison={name:case['final_rms_cm'] for name,case in gpu['cases'].items() if case.get('completed')})
    out=RUN/'consistency_first_0p5s';out.mkdir(exist_ok=True)
    (out/'report.json').write_text(json.dumps(result,indent=2))
    time=np.arange(51)*.01;fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    for pair,r in results.items():
        label=pair.replace('_',' vs ')+(' (L2 provisional)' if not r['verified'] else '')
        axes[0].plot(time,r['rms_cm'],label=label,linestyle='-' if r['verified'] else '--')
    axes[0].set_title('CIPC: first 0.5 s')
    axes[1].plot(time,results['L0_L2']['rms_cm'],'--',label='CIPC (L2 provisional)')
    for name,label in [('baseline','GPU dt=.01'),('tight_tolerance','GPU tol=1e-4'),('half_timestep','GPU dt=.005')]:
        case=gpu['cases'][name];axes[1].plot(case['time_s'],np.array(case['rms_m']['L0_L2'])*100,label=label)
    axes[1].set_title('L0 vs L2: descriptive comparison')
    for ax in axes:
        ax.set(xlabel='Time (s)',ylabel='Material-point RMS (cm)');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Common L2 grid, rest-area weighting, no alignment | CIPC tolerances: 1e-4 / 1e-3 / 1e-3',fontsize=11)
    fig.tight_layout();fig.savefig(out/'consistency.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(samples={str(step*.01):{pair:r['rms_cm'][step] for pair,r in results.items()} for step in (10,20,30,40,50)},
        final={pair:{k:v for k,v in r.items() if k not in ('rms_cm','maximum_cm')} for pair,r in results.items()},checks=checks),indent=2))


if __name__=='__main__':main()
