"""Compare saved trajectories on a common material grid; no alignment or resimulation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cipc_pd import load_hierarchy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite', type=Path)
    a = p.parse_args()
    out = a.suite / 'level_consistency'
    out.mkdir(exist_ok=True)
    comparison = json.loads((a.suite / 'comparison_audit.json').read_text())
    assert comparison['passed']
    records = []
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, constrained_layout=True)
    pairs = [(0, 1), (1, 2), (0, 2)]
    colors = ['#ba7b21', '#007b86', '#b34861']
    for row, (tag, mu) in enumerate(zip(['mu0', 'mu03', 'mu10'], [0., .3, 1.])):
        run = a.suite / tag
        m = json.loads((run / 'run.json').read_text())
        assert m['completed'] and m['material']['friction'] == mu
        h = load_hierarchy(run / 'assets', 3)
        assert all(p.zero_offset for p in h.to_finest)
        trajectories = []
        for k in range(3):
            path = run / f'L{k}/positions.npy'
            assert sha(path) == m['levels'][k]['positions_sha256']
            x = np.load(path, mmap_mode='r')
            assert np.isfinite(x).all()
            trajectories.append(x)
        assert len({len(x) for x in trajectories}) == 1
        t = np.arange(len(trajectories[0])) * m['parameters']['dt']
        fine = h.rests[-1]
        faces = h.faces[-1]
        tri = fine[faces]
        areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
        weights = np.zeros(len(fine))
        for j in range(3):
            np.add.at(weights, faces[:, j], areas/3)
        weights /= weights.sum()
        pair_records = []
        # Evaluate each level on exactly the same material points and quadrature.
        lifted = [np.stack([transfer.position(x) for x in track])
                  for transfer, track in zip(h.to_finest, trajectories)]
        for (lo, hi), color in zip(pairs, colors):
            delta = lifted[lo] - lifted[hi]
            squared = np.sum(delta*delta, axis=2)
            rms = np.sqrt(squared @ weights)
            centroids = np.einsum('tvj,v->tj', delta, weights)
            centroid = np.linalg.norm(centroids, axis=1)
            centered_delta = delta-centroids[:, None, :]
            centered = np.sqrt(np.sum(centered_delta*centered_delta, axis=2) @ weights)
            np.testing.assert_allclose(rms*rms, centroid*centroid+centered*centered, atol=1e-16, rtol=1e-11)
            assert rms[0] < 1e-13
            peak = int(np.argmax(rms))
            # Piecewise linear integration of RMS between uniformly saved states.
            mean = float(np.sum((rms[:-1]+rms[1:])*.5*np.diff(t))/(t[-1]-t[0]))
            item = dict(pair=f'L{lo}-L{hi}', mean_rms_mm=mean*1000,
                peak_rms_mm=float(rms[peak]*1000), peak_time_s=float(t[peak]),
                final_rms_mm=float(rms[-1]*1000), final_centered_rms_mm=float(centered[-1]*1000),
                final_centroid_gap_mm=float(centroid[-1]*1000),
                peak_centroid_gap_mm=float(centroid.max()*1000),
                final_max_material_point_gap_mm=float(np.sqrt(squared[-1].max())*1000),
                mean_rms_percent_of_cloth_width=mean/.78*100,
                rms_mm=(rms*1000).tolist(), centroid_gap_mm=(centroid*1000).tolist(),
                centered_rms_mm=(centered*1000).tolist())
            pair_records.append(item)
            axes[row, 0].plot(t, rms*1000, label=item['pair'], color=color)
            axes[row, 1].plot(t, centroid*1000, label=item['pair'], color=color)
        event = next(r for r in comparison['results'] if r['friction'] == mu)
        records.append(dict(friction=mu, time_s=t.tolist(), pairs=pair_records,
            first_all_inside_s=[r['first_saved_time_all_vertices_inside_s'] for r in event['metrics']],
            maximum_stretch=[r['maximum_stretch'] for r in event['audit']['levels']],
            run_sha256=sha(run / 'run.json')))
        axes[row, 0].set_title(f'mu = {mu:g} | position RMS')
        axes[row, 1].set_title(f'mu = {mu:g} | material centroid gap')
    # Common limits across friction groups allow direct visual comparison.
    for col in range(2):
        maximum = max(ax.get_ylim()[1] for ax in axes[:, col])
        for ax in axes[:, col]:
            ax.set_ylim(0, maximum)
            ax.set_ylabel('mm')
            ax.grid(alpha=.22)
            ax.legend(fontsize=9, loc='upper right')
    for ax in axes[-1]:
        ax.set_xlabel('Physical time (s)')
    fig.suptitle('Three-level consistency on common material coordinates\nRest-area weights; no rigid alignment; same-time comparison', fontsize=14)
    fig.savefig(out / 'consistency_curves.png', dpi=160)
    fig.savefig(out / 'consistency_curves.pdf')
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, constrained_layout=True)
    for ax, record in zip(axs, records):
        for pair, color in zip(record['pairs'], colors):
            ax.plot(record['time_s'], pair['rms_mm'], color=color, label=pair['pair'])
        ax.set_title(f'mu = {record["friction"]:g}')
        ax.set_xlabel('Physical time (s)')
        ax.grid(alpha=.22)
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel('Area-weighted position RMS (mm)')
    axs[-1].legend(fontsize=9)
    fig.savefig(out / 'rms_comparison.png', dpi=160)
    plt.close(fig)
    report = dict(definition='E_ab(t)=sqrt(sum_i w_i ||P_a(x_a(t))_i-P_b(x_b(t))_i||^2). All levels lifted with saved nested maps to L2 material grid; weights are normalized finest rest triangle areas lumped to vertices. No alignment or time shift. Mean is trapezoidal time average of RMS over 0..3s.',
        decomposition='RMS^2 = material_centroid_gap^2 + centered_RMS^2. Centered RMS removes translation only; it includes rotation, deformation and fold detail, not solely wrinkles.',
        scope='Consistency within coupled Semi-diagonal trajectories, not error against independent direct fine simulation or ground truth. L2 is a reference only. Saved-state metric, not continuous-path bound.',
        cloth_width_m=.78, grid_vertices=[1089,4225,16641], results=records)
    (out / 'consistency_metrics.json').write_text(json.dumps(report, indent=2))
    for r in records:
        print('mu', r['friction'], 'inside', r['first_all_inside_s'])
        for q in r['pairs']:
            print({k:v for k,v in q.items() if not isinstance(v,list)})


if __name__ == '__main__':
    main()
