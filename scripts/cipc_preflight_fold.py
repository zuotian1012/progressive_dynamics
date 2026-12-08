"""Read-only geometry, target and provenance checks for the complete first fold."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shirt_demo.assets import Robot


def preflight():
    inputs=ROOT/'output/cipc_shirt_L1_inputs_20261201'
    assets=ROOT/'output/shirt_four_level_corrected_20261130/assets'
    trajectory=ROOT/'output/shirt_L0_grasp_20261117/laydown_v2/trajectory.npz'
    plan=json.loads(trajectory.with_name('plan.json').read_text())
    meta=json.loads((inputs/'manifest.json').read_text())
    for name,digest in meta['files_sha256'].items():
        if hashlib.sha256((inputs/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed input {name}')
    for name,digest in meta['source_hashes'].items():
        path=Path(name)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed source {name}')
    if hashlib.sha256(trajectory.read_bytes()).hexdigest()!=plan['sha256']:raise ValueError('Trajectory changed')
    if meta['steps']!=3476 or meta['dt']!=1/120 or plan['stages_physical_steps']['observe_end']!=3476:
        raise ValueError('Wrong first-fold window')
    targets=np.load(inputs/'targets.npy',mmap_mode='r');robot=Robot(trajectory)
    names=[o['name'] for o in meta['objects']]
    if len(robot.q)!=1708 or targets.shape!=(3477,len(names),4,4):raise ValueError('Wrong target dimensions')
    target_error=0.
    for step in range(3477):
        index=step-1
        if index<60:q=robot.q[0]
        else:
            frame,sub=divmod(index-60,2)
            previous=robot.q[max(0,frame-1)]
            q=previous+(sub+1)/2*(robot.q[frame]-previous)
        poses=robot.poses(q)
        target_error=max(target_error,float(np.max(np.abs(targets[step]-np.array([poses[n] for n in names])))))
    if target_error>1e-12:raise ValueError('Exported control targets disagree with trajectory')
    cloth=np.load(assets/'mesh_1.npz');v=[cloth['vertices']];faces=[cloth['faces']];offset=len(v[0])
    table=np.load(inputs/'table.npz')
    pieces=[(table['vertices'],table['faces'])]
    for i in range(len(names)):
        r=np.load(inputs/f'robot_{i}.npz')
        pieces.append((r['vertices']@targets[0,i,:3,:3].T+targets[0,i,:3,3],r['faces']))
    for vertices,f in pieces:v.append(vertices);faces.append(f+offset);offset+=len(vertices)
    v=np.vstack(v);faces=np.vstack(faces)
    edges=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    import ipctk
    ipctk.set_num_threads(1)
    collision=ipctk.CollisionMesh(v,edges.astype(np.int32),faces.astype(np.int32))
    n=len(cloth['vertices']);collision.can_collide=lambda i,j:i<n or j<n
    if ipctk.has_intersections(collision,v):raise ValueError('Initial cloth intersection')
    return dict(passed=True,steps=3476,physical_seconds=3476/120,level=1,finest_proxy=3,
        cloth_vertices=n,boundary_vertices=len(v)-n,initial_cloth_static_intersections=False,
        target_reconstruction_max_error=target_error,targets_checked=3477,stages=plan['stages_physical_steps'],
        trajectory_sha256=plan['sha256'],input_manifest_sha256=hashlib.sha256((inputs/'manifest.json').read_bytes()).hexdigest(),
        scope='Initial geometry and prescribed full first-fold controls; does not establish future grasp or folding success')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=preflight();a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
