"""Sample flagged saved-frame straight segments; does not inspect native Newton paths."""
import argparse
import json
from pathlib import Path
import numpy as np
import ipctk

p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--level',type=int,default=0);a=p.parse_args()
ipctk.set_num_threads(2)
suffix='' if a.level==0 else f'_L{a.level}'
audit=json.loads((a.run/f'audit{suffix}.json').read_text())
c=np.load(a.run/f'assets/mesh_{a.level}.npz');b=np.load(a.run/'assets/obstacle.npz')
x=np.load(a.run/f'L{a.level}/positions.npy',mmap_mode='r');ox=np.load(a.run/f'L{a.level}/obstacle_positions.npy',mmap_mode='r')
f=np.vstack((c['faces'],b['faces']+len(c['vertices']))).astype(np.int32)
e=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
cm=ipctk.CollisionMesh(np.vstack((c['vertices'],b['vertices'])),e,f)
results=[]
for item in audit['ccd_limited_steps']:
    step=item['step'];before=np.vstack((x[step-1],ox[step-1]));after=np.vstack((x[step],ox[step]))
    hits=[]
    for t in np.arange(1,16)/16:
        if ipctk.has_intersections(cm,(1-t)*before+t*after):hits.append(float(t))
    results.append(dict(step=step,intersecting_interpolation_fractions=hits))
    print(step,hits,flush=True)
report=dict(checked_prefix_frames=audit['frames'],samples_per_segment=15,segments=results,
    scope='Linear interpolation between accepted saved states only, not native iterative CCD path; empty samples do not certify a whole segment.')
(a.run/f'interpolation_audit{suffix}.json').write_text(json.dumps(report,indent=2))
