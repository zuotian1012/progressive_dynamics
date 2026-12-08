"""Read-only shirt hierarchy audit and preview for the native CPU basin demo."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from check_shirt_l2_quality_fix import inspect, ipctk, plt, PolyCollection, font_manager
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from cipc_pd import load_hierarchy


def main():
    source = ROOT / 'output/shirt_L2_quality_fix_20261203/assets'
    out = ROOT / 'output/cipc_basin_shirt_asset_review_20261203'
    out.mkdir(parents=True, exist_ok=True)
    ipctk.set_num_threads(1)
    hierarchy = load_hierarchy(source, 3)
    records = []
    for k, (v, f) in enumerate(zip(hierarchy.rests, hierarchy.faces)):
        record, _ = inspect(v, f)
        edges, counts = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
        boundary = edges[counts == 1]
        ids, inverse = np.unique(boundary, return_inverse=True)
        b = inverse.reshape(-1, 2)
        degrees = np.bincount(b.ravel(), minlength=len(ids))
        assert np.all(degrees == 2)
        graph = coo_matrix((np.ones(len(b)), (b[:, 0], b[:, 1])), shape=(len(ids), len(ids)))
        transfer = hierarchy.to_finest[k]
        error = np.linalg.norm(transfer.position(v) - hierarchy.rests[-1], axis=1).max()
        assert error < 1e-12 and not record['self_intersections']
        record.update(level=f'L{k+1}', internal_index=k,
                      boundary_loops=int(connected_components(graph, directed=False, return_labels=False)),
                      euler_characteristic=int(len(v)-len(edges)+len(f)),
                      bounds_m=[v.min(0).tolist(), v.max(0).tolist()],
                      extent_m=np.ptp(v, axis=0).tolist(),
                      psq_rest_max_error_m=float(error), zero_offset=bool(transfer.zero_offset),
                      linear_only_rest_max_error_m=float(np.linalg.norm(transfer.U @ v-hierarchy.rests[-1], axis=1).max()))
        records.append(record)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.iterdir()) if p.suffix in ('.npz', '.npy')}
    report = dict(source=str(source), levels=records, source_sha256=hashes,
                  native_cpu_hierarchy_load_passed=True, simulation_run=False,
                  scope='Static geometry and CPU PSQ loader only; does not certify dynamic solver convergence.')
    (out/'asset_review.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False})
    az, el = np.deg2rad([-90, 72])
    view = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0])
    basis = np.stack([right, np.cross(view, right), view], axis=1)
    projected = [v @ basis for v in hierarchy.rests]
    low = projected[-1][:, :2].min(0)-.025
    high = projected[-1][:, :2].max(0)+.025
    center = (np.array([.70, .02, .9]) @ basis)[:2]
    radius = .045
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), facecolor='#f8fafc')
    for i, (v, f, q, record) in enumerate(zip(hierarchy.rests, hierarchy.faces, projected, records)):
        normal = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        light = np.array([.3, -.7, .64]); light /= np.linalg.norm(light)
        colors = np.array([.36, .73, .76])*(.66+.34*np.abs(normal @ light))[:, None]
        tri = q[f]; order = np.argsort(tri[:, :, 2].mean(1))
        for row in (0, 1):
            ax = axes[row, i]
            ax.add_collection(PolyCollection(tri[order, :, :2], facecolors=colors[order], edgecolors='#24505b', linewidths=.12 if row == 0 else .45))
            ax.set_aspect('equal'); ax.axis('off')
            if row == 0:
                ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1])
                ax.add_patch(Rectangle(center-radius, 2*radius, 2*radius, fill=False, edgecolor='#dc7b20', linewidth=1.5))
                ax.set_title(f'L{i+1} · '+['粗层', '中层', '细层'][i]+f'\n{len(v):,} 顶点 / {len(f):,} 三角形', fontsize=16)
            else:
                ax.set_xlim(center[0]-radius, center[0]+radius); ax.set_ylim(center[1]-radius, center[1]+radius)
                ax.set_title(f'最小角 {record["min_angle_deg"]:.2f}° · 最小三角形高度 {record["min_height_mm"]:.3f} mm', fontsize=11)
    fig.suptitle('落盆场景候选资产：最新质量修正版三层衣服', fontsize=23, y=.97)
    fig.text(.5, .918, '统一视角与尺度 · 下排为相同区域放大 · 保留原始三维形态', ha='center', fontsize=13)
    fig.text(.5, .025, '三层静态自交检查通过 · CPU 层间映射静止态重建通过 · 本次未启动仿真', ha='center', fontsize=12)
    fig.subplots_adjust(top=.84, bottom=.09, left=.025, right=.98, wspace=.08, hspace=.2)
    fig.savefig(out/'corrected_three_level_shirt.png', dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
