"""Create the approved 4225/10201/16641 cloth hierarchy and fixed 9x9 needle bed."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import save_npz

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cloth.mesh import grid,prolongation
from cipc_pd import load_hierarchy
from cipc_run_pd import obj


def anchors(coarse,fine):
    q=fine.uv*coarse.segments
    cell=np.minimum(np.floor(q).astype(int),coarse.segments-1)
    local=q-cell
    return 2*(cell[:,1]*coarse.segments+cell[:,0])+(local[:,0]<local[:,1])


def needles(shaft_radius=.003,tip_radius=.0005):
    if not 0 <= tip_radius < shaft_radius:
        raise ValueError('Require 0 <= tip radius < shaft radius')
    vertices=[];faces=[];sides=12
    # Flat bottom, shaft, tapered head, two rings approximating a rounded cap.
    cap_z=.25-tip_radius
    profile=[(0.,0.),(shaft_radius,0.),(shaft_radius,.23),
             (tip_radius,cap_z),(tip_radius/np.sqrt(2),cap_z+tip_radius/np.sqrt(2)),(0.,.25)]
    if tip_radius == 0:
        # A single apex avoids duplicate zero-radius rings and degenerate faces.
        profile=[(0.,0.),(shaft_radius,0.),(shaft_radius,.23),(0.,.25)]
    for i in range(9):
        for j in range(9):
            rings=[]
            for r,z in profile:
                ring=[]
                for k in range(sides if r else 1):
                    angle=k*2*np.pi/sides;ring.append(len(vertices))
                    vertices.append(((i-4)*.08+r*np.cos(angle),(j-4)*.08+r*np.sin(angle),z))
                rings.append(ring)
            for a,b in zip(rings[:-1],rings[1:]):
                for k in range(sides):
                    q=(k+1)%sides
                    if len(a)==1:faces.append((a[0],b[q],b[k]))
                    elif len(b)==1:faces.append((a[k],a[q],b[0]))
                    else:faces.extend(((a[k],a[q],b[q]),(a[k],b[q],b[k])))
    return np.array(vertices),np.array(faces,dtype=np.int32)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--shaft-diameter',type=float,default=.006,help='Shaft diameter in metres')
    parser.add_argument('--tip-radius',type=float,default=.0005,help='Rounded tip radius in metres; zero creates a single sharp apex')
    a=parser.parse_args()
    if not 0<=a.tip_radius<a.shaft_diameter/2<.02:
        parser.error('Require 0 <= tip radius < shaft radius < .02 m')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    meshes=[grid(n) for n in (64,100,128)];theta=np.deg2rad(7)
    rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    for k,m in enumerate(meshes):
        xy=(m.uv-.5)@rot;x=np.column_stack((xy,np.full(len(xy),.4)))
        np.savez(out/f'mesh_{k}.npz',vertices=x,faces=m.faces)
        obj(out/f'cloth_{k}.obj',x,m.faces)
        if k:save_npz(out/f'map_{k-1}_{k}.npz',prolongation(meshes[k-1],m))
    for i,j in ((0,1),(1,2),(0,2),(2,2)):
        np.save(out/f'anchors_{i}_{j}.npy',anchors(meshes[i],meshes[j]))
    x,f=needles(a.shaft_diameter/2,a.tip_radius);np.savez(out/'obstacle.npz',vertices=x,faces=f);obj(out/'obstacle.obj',x,f)
    h=load_hierarchy(out,3)
    errors=[float(np.max(np.abs(t.position(h.rests[k])-h.rests[-1]))) for k,t in enumerate(h.to_finest)]
    assert max(errors)<1e-12
    edges=np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True);assert np.all(counts==2)
    tri=x[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    assert area.min()>1e-12
    import ipctk
    cf=h.faces[0];world=np.vstack((h.rests[0],x));af=np.vstack((cf,f+len(h.rests[0]))).astype(np.int32)
    ae=np.unique(np.sort(af[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
    cm=ipctk.CollisionMesh(world,ae,af);assert not ipctk.has_intersections(cm,world)
    meta=dict(scene='needles',cloth_size=1.,cloth_rotation_deg=7.,cloth_height=.4,cloth_pins=0,
        initial_velocity=[0,0,0],needle_count=81,needle_spacing=.08,needle_height=.25,shaft_radius=a.shaft_diameter/2,
        tip_radius=a.tip_radius,initial_gap=.15,physical_floor=False,level_vertices=[len(m.uv) for m in meshes],
        tip_geometry='single_apex' if a.tip_radius==0 else 'faceted_rounded_cap',circumference_segments=12,
        level_triangles=[len(m.faces) for m in meshes],obstacle_vertices=len(x),obstacle_triangles=len(f),
        hierarchy='Adjacent barycentric maps on nonnested regular grids; to-finest U is their composition. Explicit geometric anchors; zero planar rest offsets.',
        rest_reconstruction_max_error=errors,closed_obstacle=True,initial_intersections=False,
        minimum_obstacle_triangle_area=float(area.min()),
        visualization=dict(camera_center=[0,0,.20],camera_span=1.55))
    (out/'generator_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (out/'scene.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
