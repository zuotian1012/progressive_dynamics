"""Static CPU validation and previews for the isolated L2 repair candidate."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import numpy as np
import ipctk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import font_manager
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/shirt_L2_quality_fix_20261203'
OLD = ROOT / 'output/shirt_three_level_8k_15k_28k_20261203/assets'

def read(path):
    with np.load(path) as data:
        return data['vertices'].copy(), data['faces'].copy()

def inspect(v, f):
    t = v[f]
    lengths = np.stack([np.linalg.norm(t[:, (i+1)%3]-t[:, i], axis=1) for i in range(3)], axis=1)
    area2 = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)
    heights = area2 / lengths.max(axis=1)
    angles = []
    for i in range(3):
        a, b = t[:, (i+1)%3]-t[:, i], t[:, (i+2)%3]-t[:, i]
        angles.append(np.degrees(np.arccos(np.clip(np.sum(a*b, axis=1) / (np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)), -1, 1))))
    edges, count = np.unique(np.sort(f[:, [[0,1], [1,2], [2,0]]].reshape(-1,2), axis=1), axis=0, return_counts=True)
    graph = coo_matrix((np.ones(len(edges)), (edges[:,0], edges[:,1])), shape=(len(v), len(v)))
    components = connected_components(graph, directed=False, return_labels=False)
    assert np.isfinite(v).all() and area2.min() > 0 and count.max() <= 2 and components == 1
    assert len(np.unique(np.sort(f, axis=1), axis=0)) == len(f)
    cm = ipctk.CollisionMesh(v, edges.astype(np.int32), f.astype(np.int32))
    intersections = bool(ipctk.has_intersections(cm, v))
    contacts = []
    for dhat, dmin in ((.0015, 0), (.0015, .0002), (.0018, 0)):
        c = ipctk.NormalCollisions(); c.build(cm, v, dhat, dmin)
        contacts.append(dict(dhat_m=dhat, dmin_m=dmin, PE=len(c.ev_collisions), PT=len(c.fv_collisions), EE=len(c.ee_collisions), PP=len(c.vv_collisions)))
    return dict(vertices=len(v), faces=len(f), min_angle_deg=float(np.min(angles)),
                min_height_mm=float(heights.min()*1000), below_1_8mm=int(np.sum(heights < .0018)),
                min_edge_mm=float(lengths.min()*1000), area_m2=float(area2.sum()/2),
                boundary_edges=int(np.sum(count==1)), connected_components=components,
                self_intersections=intersections, contacts=contacts), heights

def main():
    ipctk.set_num_threads(1)
    manifest = json.loads((OUT/'assets/manifest.json').read_text())
    assert manifest['nonintersecting_rest_hierarchy'] and manifest['thickness_feasible_rest_hierarchy']
    assert all(x['rest_and_topology_reconstruction_verified'] for x in manifest['expansion_histories'])
    meshes = [read(OUT/f'assets/mesh_{k}.npz') for k in range(3)]
    old_middle = read(OLD/'mesh_1.npz')
    fine = read(OLD/'mesh_2.npz')
    assert all(np.array_equal(a,b) for a,b in zip(meshes[2], fine))
    export = OUT/'meshes'; export.mkdir(exist_ok=True)
    records = []
    for i, (v, f) in enumerate(meshes):
        r, heights = inspect(v, f)
        assert r['min_height_mm'] >= 1.8-1e-9 and r['min_angle_deg'] >= 12-1e-9
        assert not r['self_intersections']
        assert all(sum(c[k] for k in ('PE','PT','EE','PP')) == 0 for c in r['contacts'])
        r['level'] = f'L{i+1}'; records.append(r)
        with (export/f'L{i+1}.obj').open('w', encoding='ascii') as stream:
            stream.write('# Coordinates in metres; independent quality-repair candidate\n')
            for point in v: stream.write('v '+' '.join(format(float(x), '.17g') for x in point)+'\n')
            for face in f: stream.write('f '+' '.join(str(int(x)+1) for x in face)+'\n')
        np.savez_compressed(export/f'L{i+1}.npz', vertices=v, faces=f)
    old_record, old_heights = inspect(*old_middle)
    new_record, new_heights = inspect(*meshes[1])
    report = dict(passed=True, before_L2=old_record, after_levels=records, finest_exactly_preserved=True,
        coarse_regenerated_for_compatible_maps=True, psq_rest_errors_m=[r['rest_max_error_m'] for r in manifest['levels']],
        expansion_histories_verified=True, simulation_run=False,
        contact_scope='Independent static IPC Toolkit; counts are not native libuipc contact counts.',
        paused_run_modified=False, old_assets_modified=False)
    (OUT/'quality_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':'Microsoft YaHei', 'axes.unicode_minus':False})
    # Identical physical view and zoom region for before/after.
    az, el = np.deg2rad([-90,72]); view = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az),np.cos(az),0]); basis = np.stack([right,np.cross(view,right),view],axis=1)
    center = (old_middle[0][old_middle[1][np.argmin(old_heights)]].mean(axis=0)@basis)[:2]
    qfine = fine[0]@basis; low=qfine[:,:2].min(axis=0)-.02; high=qfine[:,:2].max(axis=0)+.02
    fig, axes = plt.subplots(2,2,figsize=(12,11),facecolor='white')
    for col, ((v,f), heights, record, label) in enumerate(zip([old_middle,meshes[1]], [old_heights,new_heights], [old_record,new_record], ['修改前 L2','质量约束后 L2'])):
        q=v@basis; tris=q[f]; order=np.argsort(tris[:,:,2].mean(axis=1))
        colors=np.tile([.57,.80,.82,1.], (len(f),1)); colors[heights<.0018]=[.95,.26,.15,1.]
        for row in range(2):
            ax=axes[row,col]; ax.add_collection(PolyCollection(tris[order,:,:2],facecolors=colors[order],edgecolors='#234c55',linewidths=.15 if row==0 else .7))
            ax.set_aspect('equal'); ax.axis('off')
            if row==0:
                ax.set_xlim(low[0],high[0]); ax.set_ylim(low[1],high[1])
                ax.plot(*np.array([center+[-.018,-.018],center+[.018,-.018],center+[.018,.018],center+[-.018,.018],center+[-.018,-.018]]).T,color='#e58327',lw=1.5)
                ax.set_title(f'{label} | {len(v):,} 顶点\n最小角 {record["min_angle_deg"]:.2f}° · 最小高度 {record["min_height_mm"]:.3f} mm',fontsize=14)
            else:
                ax.set_xlim(center[0]-.018,center[0]+.018); ax.set_ylim(center[1]-.018,center[1]+.018)
                ax.set_title('原最薄三角形所在区域 · 相同位置与尺度',fontsize=12)
    fig.suptitle('L2 三角形网格修正对比', fontsize=22)
    fig.text(.5,.025,'红色：三角形高度 < 1.8 mm；静态网格检查，尚未重跑仿真',ha='center',fontsize=12)
    fig.subplots_adjust(top=.89,bottom=.07,hspace=.25,wspace=.07)
    fig.savefig(OUT/'L2_before_after.png',dpi=150); plt.close(fig)
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
