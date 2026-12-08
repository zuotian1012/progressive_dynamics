"""Create a zero-velocity shirt hierarchy over a fixed floor, without robots."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from cipc_run_pd import ROOT,obj


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=ROOT/'output/shirt_four_level_corrected_20261130/assets')
    p.add_argument('--steps',type=int,default=72)
    p.add_argument('--height',type=float,default=.1)
    p.add_argument('--dt',type=float,default=1/120)
    a=p.parse_args();out=a.output.resolve()
    if a.height<=.002 or a.steps<1 or a.dt<=0:raise ValueError('Require positive dt/steps and separated initial cloth')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    mesh=np.load(a.assets/'mesh_1.npz');v=mesh['vertices']
    shift=np.array([-np.mean(v[:,0]),-np.mean(v[:,1]),a.height-v[:,2].min()])
    for k in (1,2,3):
        m=np.load(a.assets/f'mesh_{k}.npz')
        obj(out/f'cloth_{k}.obj',m['vertices']+shift,m['faces'])
    floor=trimesh.creation.box(extents=[3.,3.,.1])
    vertices=floor.vertices+[0,0,-.05]
    obj(out/'table.obj',vertices,floor.faces)
    np.savez(out/'table.npz',vertices=vertices,faces=floor.faces)
    np.save(out/'targets.npy',np.zeros((a.steps+1,0,4,4)))
    sources=[a.assets/name for name in ('mesh_1.npz','mesh_2.npz','mesh_3.npz','map_1_2.npz','map_2_3.npz',
                                      'anchors_1_2.npy','anchors_1_3.npy','anchors_2_3.npy')]
    sources.append(Path(__file__).resolve())
    meta=dict(scene='freefall_ground',assets=str(a.assets.resolve()),level=1,available_levels=[1,2,3],finest=3,
        steps=a.steps,dt=a.dt,objects=[],initial_translation=shift.tolist(),initial_minimum_height=a.height,
        initial_velocity=[0,0,0],ground_height=0.,cloth_pins=0,
        tolerance_reference=dict(value=.001,paper='Progressive Dynamics for Cloth and Shell Animation (2024)',
            section='Time Integration paragraph',local_text='tmp/pdfs/paper2.txt:953-958',
            note='Paper states 1e-3 using Li et al. 2021 measure; no three-actual-log requirement. Optional coarse preview stopping is recorded by the runner.'),
        source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        files_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file()},
        limitations=['Controlled drop experiment, not an author-provided paper scene',
            'L1 defines the common initial translation; all levels start at rest; no robot meshes or cloth attachments'])
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
