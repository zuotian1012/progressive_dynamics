"""Compare completed garment trajectories using full PSQ material correspondence."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['NUMBA_NUM_THREADS'] = '2'
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from cipc_pd import load_hierarchy
from cipc_report_paper_demos import Scene, label


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    out = run / 'level_consistency'
    out.mkdir(exist_ok=True)
    meta = json.loads((run / 'run.json').read_text())
    assert meta['completed'] and len(meta['levels']) == 3
    hierarchy = load_hierarchy(run / 'assets', 3)
    dt = meta['parameters']['dt']
    tracks = []
    for k, record in enumerate(meta['levels']):
        path = run / f'L{k}/positions.npy'
        assert record['completed'] and sha(path) == record['positions_sha256']
        x = np.load(path)
        assert x.shape == (meta['parameters']['steps'] + 1, len(hierarchy.rests[k]), 3)
        assert np.isfinite(x).all()
        tracks.append(x)
    time = np.arange(len(tracks[0])) * dt
    fine, faces = hierarchy.rests[-1], hierarchy.faces[-1]
    tri = fine[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
    weights = np.zeros(len(fine))
    for j in range(3):
        np.add.at(weights, faces[:, j], areas/3)
    weights /= weights.sum()
    lifted = []
    for k, (transfer, track) in enumerate(zip(hierarchy.to_finest, tracks)):
        lifted.append(np.stack([transfer.position(x) for x in track]))
        assert np.isfinite(lifted[-1]).all()
        assert np.max(np.abs(lifted[-1][0]-fine)) < 1e-12
        print(f'Lifted L{k+1} with full PSQ', flush=True)
    velocities = [np.diff(x, axis=0)/dt for x in lifted]
    colors = ['#ba7b21', '#007b86', '#b34861']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    pairs = []
    for (lo, hi), color in zip([(0, 1), (1, 2), (0, 2)], colors):
        delta = lifted[lo]-lifted[hi]
        squared = np.sum(delta**2, axis=2)
        rms = np.sqrt(squared @ weights)
        dc = np.einsum('tvj,v->tj', delta, weights)
        centroid = np.linalg.norm(dc, axis=1)
        centered = np.sqrt(np.sum((delta-dc[:, None])**2, axis=2) @ weights)
        np.testing.assert_allclose(rms**2, centroid**2+centered**2, atol=1e-16)
        vrms = np.sqrt(np.sum((velocities[lo]-velocities[hi])**2, axis=2) @ weights)
        peak = int(rms.argmax())
        final_dist = np.sqrt(squared[-1])
        order = np.argsort(final_dist)
        p95 = final_dist[order][np.searchsorted(np.cumsum(weights[order]), .95)]
        item = dict(pair=f'L{lo+1}-L{hi+1}', mean_rms_mm=float(np.sum((rms[:-1]+rms[1:])*.5*np.diff(time))/time[-1]*1000),
                    peak_rms_mm=float(rms[peak]*1000), peak_time_s=float(time[peak]),
                    final_rms_mm=float(rms[-1]*1000), final_centered_rms_mm=float(centered[-1]*1000),
                    final_centroid_gap_mm=float(centroid[-1]*1000), final_area_weighted_p95_gap_mm=float(p95*1000),
                    final_max_material_point_gap_mm=float(final_dist.max()*1000),
                    peak_velocity_rms_difference_m_s=float(vrms.max()),
                    rms_mm=(rms*1000).tolist(), centered_rms_mm=(centered*1000).tolist(),
                    centroid_gap_mm=(centroid*1000).tolist(), velocity_rms_difference_m_s=vrms.tolist())
        pairs.append(item)
        axes[0, 0].plot(time, rms*1000, color=color, label=item['pair'])
        axes[0, 1].plot(time, centroid*1000, color=color, label=item['pair'])
    levels = []
    for k, (native, x, v, color) in enumerate(zip(tracks, lifted, velocities, colors)):
        center = np.einsum('tvj,v->tj', x, weights)
        speed = np.sqrt(np.sum(v*v, axis=2) @ weights)
        inside = np.all((np.linalg.norm(native[:, :, :2], axis=2)<.44) & (native[:, :, 2]<.33), axis=1)
        stable_inside = np.logical_and.accumulate(inside[::-1])[::-1]
        slow = speed < .001
        stable_slow = np.logical_and.accumulate(slow[::-1])[::-1]
        peak = int(speed.argmax())
        levels.append(dict(level=f'L{k+1}', vertices=len(native[0]), faces=len(hierarchy.faces[k]),
            first_saved_time_all_inside_s=float(time[np.flatnonzero(inside)[0]]) if inside.any() else None,
            all_inside_through_end_from_s=float(time[np.flatnonzero(stable_inside)[0]]) if stable_inside.any() else None,
            speed_below_1mm_s_through_end_from_s=float(time[1:][np.flatnonzero(stable_slow)[0]]) if stable_slow.any() else None,
            peak_area_weighted_rms_speed_m_s=float(speed[peak]), peak_speed_interval_end_s=float(time[peak+1]),
            final_area_weighted_rms_speed_mm_s=float(speed[-1]*1000),
            final_max_native_vertex_speed_mm_s=float(np.linalg.norm((native[-1]-native[-2])/dt, axis=1).max()*1000),
            final_centroid_m=center[-1].tolist(), final_native_min_m=native[-1].min(0).tolist(),
            final_native_max_m=native[-1].max(0).tolist(), final_native_extent_mm=(np.ptp(native[-1], axis=0)*1000).tolist(),
            final_inside=bool(inside[-1]), centroid_m=center.tolist(), area_weighted_rms_speed_m_s=speed.tolist(),
            preview_steps=[s['step'] for s in meta['levels'][k]['steps'] if s.get('preview_stop')]))
        axes[1, 0].plot(time, center[:, 2], color=color, label=f'L{k+1}')
        axes[1, 1].plot(time[1:], speed, color=color, label=f'L{k+1}')
    for ax, title, unit in zip(axes.flat, ['Material position difference', 'Material centroid difference', 'Material centroid height', 'Material RMS speed'], ['mm', 'mm', 'm', 'm/s']):
        ax.set(title=title, xlabel='Physical time (s)', ylabel=unit, ylim=(0, None))
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Sideways 90-degree shirt drop | mu=0.3\nFull PSQ to finest material grid; rest-area weights; no time shift or rigid alignment')
    fig.savefig(out/'consistency_curves.png', dpi=170)
    fig.savefig(out/'consistency_curves.pdf')
    plt.close(fig)
    report = dict(run=str(run), run_sha256=sha(run/'run.json'), time_s=time.tolist(), levels=levels, pairs=pairs,
        definition='Full nonlinear PSQ (including offsets) lifts every level to finest material vertices. Normalized finest rest-area lumped weights. Same saved times; no rigid alignment or temporal shift. Velocity is interval displacement/dt of lifted material positions.',
        centered_definition='Translation only removed; centered RMS still includes rotation and fold deformation.',
        inside_definition='All native vertices have radial XY coordinate <0.44m and z<0.33m; geometric event proxy, not a collision/contact certificate.',
        scope='Consistency of coupled progressive trajectories, not independent fine-reference accuracy or mesh convergence proof. No new intersection/CCD audit. Speed threshold is a descriptive 1mm/s RMS threshold, not the solver convergence tolerance.')
    (out/'consistency_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'levels':[{k:v for k,v in r.items() if k not in ('centroid_m','area_weighted_rms_speed_m_s')} for r in levels], 'pairs':[{k:v for k,v in r.items() if not isinstance(v,list)} for r in pairs]}, indent=2), flush=True)
    scenes = [Scene(run, k) for k in range(3)]
    # Same camera and scale in every column; original saved geometry, no lifting for images.
    sheet = Image.new('RGB', (2100, 1120), '#e9e9e1')
    draw = ImageDraw.Draw(sheet)
    label(draw, (24, 16), '侧立 90° 落盆 · 最终形态 t = 3.00 s · 三层同尺度', 30)
    for k, scene in enumerate(scenes):
        scene.camera = {'camera_center':[0,0,.14], 'camera_span':1.05}
        for row, el in enumerate([48, 85]):
            scene.cache = None
            sheet.paste(scene.render(150, 700, 500, elevation=el), (k*700, 100+row*500))
        label(draw, (25+k*700, 65), f'L{k+1} · {len(scene.x[0]):,} 顶点', 24)
    sheet.save(out/'final_shapes.png')
    print('Comparison artifacts complete', flush=True)


if __name__ == '__main__':
    main()
