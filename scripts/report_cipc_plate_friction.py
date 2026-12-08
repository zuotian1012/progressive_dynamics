"""Friction ablation on identical CIPC meshes and common physical timestamps."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.linalg import splu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cipc_run_plate_friction_control import ROOT,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve()
    m=json.loads((run/'run.json').read_text());assert json.loads((run/'control_audit.json').read_text())['passed']
    old=ROOT/'output/cipc_vertical_plate_velpro_L12_tol1e-3_20261205';om=json.loads((old/'run.json').read_text())
    assert m['binary_sha256']==om['binary_sha256'] and m['tolerance_by_level']==om['tolerance_by_level']
    for key,value in om['material'].items():
        if key!='friction':assert m['material'][key]==value
    for name,sha in m['assets_sha256'].items():assert sha==om['assets_sha256'][name]
    assets=run/'assets';mesh=np.load(assets/'mesh_2.npz');v,f=mesh['vertices'],mesh['faces'];t=v[f]
    area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    w=np.bincount(f.ravel(),weights=np.repeat(area/3,3),minlength=len(v));w/=w.sum()
    U1=load_npz(assets/'map_1_2.npz');U0=U1@load_npz(assets/'map_0_1.npz')
    count=m['parameters']['steps'];dt=m['parameters']['dt'];assert dt==om['parameters']['dt']
    known=json.loads((old/'integrity_diagnostic_L2.json').read_text())['files']
    cases={};fig,axes=plt.subplots(1,3,figsize=(14,4))
    for label,path,meta in [('mu_0p3',old,om),('mu_0',run,m)]:
        hashes={}
        for k in range(3):
            sha=digest(path/f'L{k}/positions.npy');expected=next(r for r in meta['levels'] if r['level']==k)['positions_sha256']
            if sha!=expected:assert label=='mu_0p3' and known[f'L{k}\\positions.npy']['observed_sha256']==sha
            hashes[str(k)]=dict(actual=sha,recorded=expected,matched=sha==expected)
        tracks=[np.load(path/f'L{k}/positions.npy',mmap_mode='r')[:count+1] for k in range(3)]
        pairs={f'L{i}_L{j}':[] for i,j in [(0,1),(1,2),(0,2)]}
        for step in range(count+1):
            y=[U0@tracks[0][step],U1@tracks[1][step],tracks[2][step]]
            for i,j in [(0,1),(1,2),(0,2)]:pairs[f'L{i}_L{j}'].append(float(np.sqrt(w@np.sum((y[j]-y[i])**2,axis=1))*100))
        cases[label]=dict(friction=meta['material']['friction'],source_hashes=hashes,rms_cm=pairs,final_rms_cm={k:v[-1] for k,v in pairs.items()})
        for ax,(pair,values) in zip(axes,pairs.items()):
            ax.plot(np.arange(count+1)*dt,values,label=f"mu={meta['material']['friction']}"+(' (L2 provisional)' if label=='mu_0p3' and 'L2' in pair else ''))
            ax.set(title=pair.replace('_',' vs '),xlabel='Time (s)',ylabel='Material-point RMS (cm)');ax.grid(alpha=.25)
    for ax in axes:ax.legend(fontsize=8)
    fig.suptitle('CIPC VelPro friction control | Same L2 grid, same dt and per-level tolerances')
    fig.tight_layout();fig.savefig(run/'friction_comparison.png',dpi=160);plt.close(fig)
    result=dict(duration_s=count*dt,metric='Rest-area-weighted Euclidean material-point RMS on common L2 grid; no rigid alignment',cases=cases,
        caveat='Original friction=0.3 L2 checksum remains unresolved; comparisons involving that trajectory are provisional. New friction=0 trajectory has per-frame and full-array integrity checks.')
    (run/'friction_comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v['final_rms_cm'] for k,v in cases.items()},indent=2))


if __name__=='__main__':main()
