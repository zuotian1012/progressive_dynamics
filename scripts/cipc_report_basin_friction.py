"""Audit matching three-level basin runs and render a synchronized friction comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import load_npz

from cipc_report_paper_demos import Scene, audit, label


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', type=Path)
    parser.add_argument('--assets', type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite
    tags, mus = ['mu0', 'mu03', 'mu10'], [0., .3, 1.]
    runs = [suite / tag for tag in tags]
    metadata = [json.loads((run / 'run.json').read_text()) for run in runs]
    if not json.loads((suite / 'suite.json').read_text())['completed']:
        raise ValueError('Suite is incomplete')
    reference = metadata[0]
    for run, m, mu in zip(runs, metadata, mus):
        if not m['completed'] or len(m['levels']) != 3:
            raise ValueError(f'Incomplete run: {run}')
        assert m['material']['friction'] == mu
        for section in ('parameters', 'material'):
            assert {k: v for k, v in m[section].items() if k != 'friction'} == {
                k: v for k, v in reference[section].items() if k != 'friction'}
        for key in ('binary_sha256', 'sources_sha256', 'elastic_hessian'):
            assert m[key] == reference[key], key
        for name in ['obstacle.npz'] + [f'mesh_{k}.npz' for k in range(3)]:
            current = np.load(run / 'assets' / name)
            previous = np.load(runs[0] / 'assets' / name)
            approved = np.load(args.assets / name)
            for field in current.files:
                np.testing.assert_array_equal(current[field], previous[field])
                np.testing.assert_allclose(current[field], approved[field], atol=1e-15, rtol=0)
        for k in range(2):
            name = f'map_{k}_{k+1}.npz'
            for other in (runs[0] / 'assets', args.assets):
                difference = load_npz(run / 'assets' / name) - load_npz(other / name)
                assert difference.nnz == 0
    results = []
    dt = reference['parameters']['dt']
    for run, m, mu in zip(runs, metadata, mus):
        report = audit(run, m)
        assert report['passed'] and all(r['native_history_below_tolerance'] for r in report['levels'])
        metrics = []
        for k in range(3):
            x = np.load(run / f'L{k}/positions.npy', mmap_mode='r')
            inside = ((np.linalg.norm(x[:, :, :2], axis=2) < .44) & (x[:, :, 2] < .33)).mean(1)
            reached = np.flatnonzero(inside == 1)
            metrics.append(dict(level=k,
                first_saved_time_all_vertices_inside_s=float(reached[0]*dt) if len(reached) else None,
                final_fraction_inside=float(inside[-1]),
                final_height_range_m=[float(x[-1, :, 2].min()), float(x[-1, :, 2].max())],
                final_mean_vertex_speed_m_per_s=float(np.linalg.norm((x[-1]-x[-2])/dt, axis=1).mean()),
                inside_fraction_by_step=inside.tolist()))
        results.append(dict(friction=mu, audit=report, metrics=metrics))
    out = suite / 'film'
    out.mkdir(exist_ok=True)
    summary = dict(passed=True, all_nine_levels_completed=True, same_parameters_except_friction=True,
                   approved_assets_match_within_m=1e-15, saved_states=1359, steps=1350,
                   physical_seconds_per_level=3., results=results,
                   metric_scope='Inside means XY radius <0.44m and z<0.33m; a geometric descriptor, not contact classification. Speed is last-step vertex displacement / dt. Saved-state intersection audit is not independent continuous CCD certification.')
    (suite / 'comparison_audit.json').write_text(json.dumps(summary, indent=2))
    print('All nine levels audited; rendering comparison', flush=True)
    scenes = [Scene(run, 2) for run in runs]
    fps, count, duration = 30, reference['parameters']['steps'], reference['parameters']['steps']*dt
    total = round((2+4*duration)*fps)
    timeline, gif = [], []
    movie = out / 'basin_friction_720p.mp4'
    with imageio.get_writer(movie, fps=fps, codec='libx264', macro_block_size=2,
            ffmpeg_params=['-crf', '18', '-preset', 'medium', '-threads', '2', '-movflags', '+faststart']) as writer:
        for i in range(total):
            t = i/fps
            if t < 1:
                step, section, elevation = 0, 'opening', 48
            elif t < 1+2*duration:
                step, section, elevation = min(count, round((t-1)*.5/dt)), 'oblique', 48
            elif t < 1+4*duration:
                step, section, elevation = min(count, round((t-1-2*duration)*.5/dt)), 'overhead', 78
            else:
                step, section, elevation = count, 'final_hold', 78
            frame = Image.new('RGB', (1280, 720), '#e9e9e1')
            for j, scene in enumerate(scenes):
                frame.paste(scene.render(step, 426, 550, elevation=elevation), (426*j, 105))
            draw = ImageDraw.Draw(frame)
            label(draw, (30, 20), '落盆 / 三种摩擦 · 同一物理时刻', 28)
            label(draw, (31, 60), 'L2 · 每组 16,641 顶点 / 32,768 三角形', 18)
            for j, mu in enumerate(mus):
                label(draw, (30+j*426, 94), f'μ = {mu:g}', 23)
            label(draw, (30, 677), f't = {step*dt:.2f}s · '+('定格' if section in ('opening', 'final_hold') else '0.5× 慢放'), 18)
            label(draw, (750, 677), '俯视 · 观察折叠与滑移' if elevation == 78 else '斜视 · 观察落入过程', 18)
            writer.append_data(np.asarray(frame))
            timeline.append(dict(frame=i, step=step, section=section))
            if section == 'oblique' and i % 6 == 0:
                gif.append(frame.resize((896, 504), Image.Resampling.LANCZOS))
            if i % 120 == 0:
                print(f'Rendered comparison {i}/{total}', flush=True)
    gif[0].save(out / 'basin_friction.gif', save_all=True, append_images=gif[1:], duration=200, loop=0)
    manifest = dict(completed=True, frames=total, fps=fps, seconds=total/fps,
        physical_seconds=duration, timeline=timeline, video_sha256=digest(movie),
        run_sha256={tag: digest(run / 'run.json') for tag, run in zip(tags, runs)},
        geometry='Exact saved cloth and obstacle vertices, smooth shading only, no temporal interpolation.')
    (out / 'render_manifest.json').write_text(json.dumps(manifest, indent=2))
    reader = imageio.get_reader(movie)
    media = reader.get_meta_data()
    sheet = Image.new('RGB', (1280, 480))
    samples = [30, 48, 90, 150, 240, total-15]
    decoded = 0
    for i, frame in enumerate(reader):
        assert frame.shape == (720, 1280, 3)
        if i in samples:
            j = samples.index(i)
            sheet.paste(Image.fromarray(frame).resize((426, 240), Image.Resampling.LANCZOS), ((j % 3)*426, (j // 3)*240))
        decoded += 1
    reader.close()
    assert decoded == total and media['fps'] == fps and digest(movie) == manifest['video_sha256']
    sheet.save(out / 'decoded_contact_sheet.jpg')
    (out / 'media_check.json').write_text(json.dumps(dict(passed=True, decoded_frames=decoded,
        fps=fps, width=1280, height=720, seconds=decoded/fps, video_sha256=digest(movie)), indent=2))
    print('Comparison and full-frame decode check complete', flush=True)


if __name__ == '__main__':
    main()
