"""Place the corrected shirt hierarchy above the basin and validate its rest state."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
import ipctk
from cipc_run_paper_demos import basin
from cipc_pd import load_hierarchy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tilt-axis',choices=['x','y'],default='y')
    p.add_argument('--tilt-degrees',type=float,default=0.)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    ipctk.set_num_threads(1)
    fine=np.load(source/'mesh_2.npz')['vertices']
    if not np.isfinite(a.tilt_degrees):p.error('Tilt must be finite')
    angle=np.deg2rad(a.tilt_degrees);c,s=np.cos(angle),np.sin(angle)
    rotation=np.array([[1,0,0],[0,c,-s],[0,s,c]]) if a.tilt_axis=='x' else np.array([[c,0,s],[0,1,0],[-s,0,c]])
    rotated=fine@rotation.T
    center=(rotated.min(0)+rotated.max(0))/2
    translation=np.array([.10-center[0],-center[1],.40-rotated[:,2].min()])
    original=load_hierarchy(source,3)
    for src in source.iterdir():
        if src.suffix in ('.npy','.npz','.json'):
            shutil.copy2(src,out/src.name)
    for k in range(3):
        with np.load(source/f'mesh_{k}.npz') as data:
            np.savez(out/f'mesh_{k}.npz',vertices=data['vertices']@rotation.T+translation,faces=data['faces'])
    bv,bf=basin();np.savez(out/'obstacle.npz',vertices=bv,faces=bf)
    h=load_hierarchy(out,3);checks=[]
    for k,(v,f) in enumerate(zip(h.rests,h.faces)):
        vertices=np.concatenate([v,bv]);faces=np.concatenate([f,bf+len(v)])
        edges=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
        cm=ipctk.CollisionMesh(vertices,edges.astype(np.int32),faces.astype(np.int32))
        intersection=bool(ipctk.has_intersections(cm,vertices))
        error=float(np.linalg.norm(h.to_finest[k].position(v)-h.rests[-1],axis=1).max())
        clearance=float(v[:,2].min()-bv[:,2].max())
        old=original.rests[k]
        perturbation=.003*np.column_stack([np.sin(4*old[:,1]),np.cos(5*old[:,0]),np.sin(3*old[:,0]+2*old[:,1])])
        probe=old+perturbation
        expected=original.to_finest[k].position(probe)@rotation.T+translation
        equivariance=float(np.linalg.norm(h.to_finest[k].position(probe@rotation.T+translation)-expected,axis=1).max())
        tri_old=old[f];tri_new=v[f]
        edge_error=float(np.max(np.abs(np.linalg.norm(tri_old[:,1:]-tri_old[:,:1],axis=2)-np.linalg.norm(tri_new[:,1:]-tri_new[:,:1],axis=2))))
        assert not intersection and error<1e-12 and clearance>.069 and equivariance<1e-12 and edge_error<1e-12
        checks.append(dict(level=k,vertices=len(v),faces=len(f),combined_intersections=intersection,
                           psq_rest_error_m=error,vertical_clearance_m=clearance,
                           rigid_transform_edge_error_m=edge_error,psq_deformed_rotation_equivariance_error_m=equivariance,
                           bounds_m=[v.min(0).tolist(),v.max(0).tolist()]))
    scene=dict(scene='basin',cloth_pins=0,physical_floor=False,source=str(source),
               hierarchy='Nonplanar shirt, full PSQ offsets and compatible anchors.',
               translation_m=translation.tolist(),scale=1.,initial_lowest_z_m=.40,
               tilt_axis=a.tilt_axis,tilt_degrees=a.tilt_degrees,rotation_matrix=rotation.tolist(),
               transform_convention='row-vector vertices @ rotation.T + translation; same rigid transform at all levels',
               source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in source.iterdir() if f.suffix in ('.npz','.npy')},
               preflight=checks,preflight_passed=True)
    if a.tilt_degrees:
        scene['visualization']=dict(camera_center=[0.,0.,.50],camera_span=1.72)
    (out/'scene.json').write_text(json.dumps(scene,indent=2),encoding='utf-8')
    print(json.dumps(scene,indent=2))


if __name__=='__main__':main()
