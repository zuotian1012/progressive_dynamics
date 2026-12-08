"""Create independent bunny-stage assets and audit initial collision geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import ipctk


def cylinder(radius, bottom, top, count=96):
    t=np.arange(count)*2*np.pi/count
    ring=np.column_stack((radius*np.cos(t),radius*np.sin(t)))
    x=np.vstack((np.column_stack((ring,np.full(count,bottom))),
                 np.column_stack((ring,np.full(count,top))),[[0,0,bottom],[0,0,top]]))
    f=[]
    for i in range(count):
        j=(i+1)%count
        f.extend([[i,j,j+count],[i,j+count,i+count],
                  [2*count,j,i],[2*count+1,i+count,j+count]])
    return x,np.asarray(f,dtype=np.int32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    angle=np.deg2rad(3)
    R=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
    translation=np.array([-.14,0,.02]);center=np.array([.18,0,.6])
    source_hashes={}
    for path in a.source.iterdir():
        if path.suffix not in ('.npz','.npy'):continue
        source_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        if path.name.startswith('mesh_'):
            with np.load(path) as m:
                content={key:m[key] for key in m.files}
            content['vertices']=(content['vertices']-center)@R.T+center+translation
            np.savez(a.output/path.name,**content)
        elif path.name!='bunny.npz':shutil.copy2(path,a.output/path.name)
    b=np.load(a.source/'bunny.npz')
    disk=cylinder(.65,-.16,-.0002)
    floor=(np.array([[-2,-2,-.161],[2,-2,-.161],[2,2,-.161],[-2,2,-.161]]),np.array([[0,1,2],[0,2,3]]))
    parts=[('bunny',b['vertices'],b['faces']),('pedestal',*disk),('floor',*floor)]
    xs=[];fs=[];offset=0;metadata=[]
    for name,x,f in parts:
        np.savez(a.output/f'stage_{name}.npz',vertices=x,faces=f)
        xs.append(x);fs.append(f+offset)
        metadata.append(dict(name=name,vertex_start=offset,vertices=len(x),faces=len(f)))
        offset+=len(x)
    bv=np.concatenate(xs);bf=np.concatenate(fs).astype(np.int32)
    # The native runner's fixed obstacle bundle retains its historical filename.
    np.savez(a.output/'bunny.npz',vertices=bv,faces=bf)
    ipctk.set_num_threads(2);checks=[]
    for level in (0,1):
        m=np.load(a.output/f'mesh_{level}.npz');x=m['vertices'];f=m['faces']
        v=np.vstack((x,bv));faces=np.vstack((f,bf+len(x))).astype(np.int32)
        edges=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
        collision=ipctk.CollisionMesh(v,edges,faces)
        checks.append(dict(level=level,vertices=len(x),initial_intersections=bool(ipctk.has_intersections(collision,v))))
    manifest=dict(scene='bunny_stage',ground_enabled=True,ground_z=-.161,
        pedestal_radius=.65,pedestal_top=-.0002,pedestal_bottom=-.16,
        cloth_rotation_degrees=3,cloth_translation=translation.tolist(),
        cloth_rotation_center=center.tolist(),parts=metadata,source=str(a.source.resolve()),
        source_sha256=source_hashes,checks=checks,
        passed=not any(q['initial_intersections'] for q in checks))
    (a.output/'scene.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:manifest[k] for k in ('scene','checks','passed')},indent=2))
    if not manifest['passed']:raise SystemExit(1)


if __name__=='__main__':main()
