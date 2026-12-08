"""Export the corrected shirt and existing robot target trajectory for C-IPC."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shirt_demo.assets import Robot
from cipc_run_pd import obj


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=ROOT/'output/shirt_four_level_corrected_20261130/assets')
    p.add_argument('--trajectory',type=Path,default=ROOT/'output/shirt_L0_grasp_20261117/laydown_v2/trajectory.npz')
    a=p.parse_args();out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    robot=Robot(a.trajectory);colliders=robot.collisions();steps=3476;settle=60
    targets=[]
    for step in range(steps+1):
        index=step-1
        if index<settle:q=robot.q[0]
        else:
            frame,sub=divmod(index-settle,2)
            previous=robot.q[max(0,frame-1)]
            q=previous+(sub+1)/2*(robot.q[frame]-previous)
        poses=robot.poses(q);targets.append([poses[name] for name,_,_ in colliders])
    targets=np.asarray(targets);np.save(out/'targets.npy',targets)
    objects=[];fixed=trimesh.creation.box(extents=[1,2,.8])
    obj(out/'table.obj',fixed.vertices+[.65,0,.4],fixed.faces)
    np.savez(out/'table.npz',vertices=fixed.vertices+[.65,0,.4],faces=fixed.faces)
    for i,(name,v,f) in enumerate(colliders):
        np.savez(out/f'robot_{i}.npz',vertices=v,faces=f)
        initial=v@targets[0,i,:3,:3].T+targets[0,i,:3,3]
        obj(out/f'robot_{i}.obj',initial,f)
        objects.append(dict(name=name,vertices=len(v),faces=len(f)))
    for k in (1,3):
        mesh=np.load(a.assets/f'mesh_{k}.npz');obj(out/f'cloth_{k}.obj',mesh['vertices'],mesh['faces'])
    files=[a.trajectory,ROOT/'shirt_demo/assets.py',Path(__file__).resolve()]
    files+=list(a.assets.glob('*.npz'))+list(a.assets.glob('*.npy'))
    meta=dict(assets=str(a.assets.resolve()),level=1,finest=3,steps=steps,settle_steps=settle,dt=1/120,
        trajectory=str(a.trajectory.resolve()),objects=objects,
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()},
        limitations=['Robot follows prescribed native C-IPC Dirichlet targets; no libuipc compliant ABD drive',
                    'L1 is the independent root; L3 supplies PSQ shell elasticity; no reused libuipc parent'])
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(dict(output=str(out),steps=steps,robot_objects=objects),indent=2))


if __name__=='__main__':main()
