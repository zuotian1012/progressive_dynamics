"""One full-time synchronized three-level movie per friction coefficient."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from cipc_report_paper_demos import Scene, label


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(run, *, audit_required=True, garment=False):
    m = json.loads((run / 'run.json').read_text())
    assert m['completed'] and len(m['levels']) == 3
    if audit_required:
        checked = json.loads((run / 'audit.json').read_text())
        assert checked['passed']
        assert all(r['native_history_below_tolerance'] for r in checked['levels'])
    count, dt = m['parameters']['steps'], m['parameters']['dt']
    for r in m['levels']:
        assert r['completed'] and r['completed_steps'] == count
        for name in ('positions', 'obstacle_positions'):
            assert sha(run / f'L{r["level"]}/{name}.npy') == r[name+'_sha256']
            track = np.load(run / f'L{r["level"]}/{name}.npy', mmap_mode='r')
            assert len(track) == count+1 and np.isfinite(track).all()
    out = run / 'three_levels_sync'
    out.mkdir(exist_ok=True)
    scenes = [Scene(run, k) for k in range(3)]
    fps, width, height = 30, 1920, 1080
    duration = count * dt
    total = round((2+4*duration)*fps)
    mu = m['material']['friction']
    scene_meta=json.loads((run/'assets/scene.json').read_text())
    title=('衣服落盆' if garment else '落盆')
    if garment and scene_meta.get('tilt_degrees'):
        title=f'衣服侧立 {scene_meta["tilt_degrees"]:g}° 落盆'
    timeline = []
    movie = out / 'three_levels_sync_1080p.mp4'
    with imageio.get_writer(movie, fps=fps, codec='libx264', macro_block_size=2,
            ffmpeg_params=['-crf', '18', '-preset', 'medium', '-threads', '2', '-movflags', '+faststart']) as writer:
        for i in range(total):
            t = i/fps
            if t < 1:
                step, phase, elevation = 0, 'opening', 48
            elif t < 1+2*duration:
                step, phase, elevation = min(count, round((t-1)*.5/dt)), 'oblique', 48
            elif t < 1+4*duration:
                step, phase, elevation = min(count, round((t-1-2*duration)*.5/dt)), 'overhead', 78
            else:
                step, phase, elevation = count, 'final_hold', 78
            frame = Image.new('RGB', (width, height), '#e9e9e1')
            for k, scene in enumerate(scenes):
                frame.paste(scene.render(step, 640, 820, elevation=elevation), (k*640, 150))
            d = ImageDraw.Draw(frame)
            label(d, (42, 24), title+f' · μ = {mu:g} · 三层同步', 40)
            label(d, (44, 83), '同一物理时刻 / 相同相机 / 相同空间比例', 24)
            if garment:
                previews=sum(r.get('preview_stopped_steps',0) for r in m['levels'])
                label(d, (1280, 83), f'含 {previews} 次粗层预览退出', 24)
            for k, scene in enumerate(scenes):
                label(d, (38+k*640, 133), f'L{k+int(garment)} · {len(scene.x[0]):,} 顶点 · {len(scene.f):,} 面', 25)
            label(d, (43, 1018), f't = {step*dt:.2f}s · '+('定格' if phase in ('opening', 'final_hold') else '0.5× 慢放'), 26)
            label(d, (1380, 1018), '俯视 / 折叠细节' if elevation == 78 else '斜视 / 落入过程', 26)
            writer.append_data(np.asarray(frame))
            if i == 0:
                frame.save(out / 'opening.png')
            timeline.append(dict(frame=i, step_by_level=[step]*3, physical_time_s=step*dt,
                                 section=phase, elevation_degrees=elevation))
            if i % 120 == 0:
                print(f'{run.name}: {i}/{total}', flush=True)
    manifest = dict(completed=True, friction=mu, frames=total, fps=fps, width=width, height=height,
        seconds=total/fps, physical_seconds=duration, levels=[0, 1, 2], columns='L1 / L2 / L3' if garment else 'L0 / L1 / L2',
        validation_scope='Completed trajectory hashes, finite states and media decoding; no new simulation audit.' if not audit_required else 'Existing simulation audit plus trajectory and media verification.',
        geometry='Exact saved cloth and obstacle vertices, smooth shading only. No spatial or temporal interpolation. Background floor is visual only.',
        all_frames_show_all_three_levels=True, all_columns_use_same_step_and_camera=True,
        run_sha256=sha(run / 'run.json'), video_sha256=sha(movie), timeline=timeline)
    (out / 'render_manifest.json').write_text(json.dumps(manifest, indent=2))
    reader = imageio.get_reader(movie)
    meta = reader.get_meta_data()
    samples = [30, 48, 90, 150, 240, total-15]
    sheet = Image.new('RGB', (1920, 720))
    decoded = 0
    for i, frame in enumerate(reader):
        assert frame.shape == (height, width, 3)
        if i in samples:
            j = samples.index(i)
            sheet.paste(Image.fromarray(frame).resize((640, 360), Image.Resampling.LANCZOS), ((j % 3)*640, (j // 3)*360))
        decoded += 1
    reader.close()
    assert decoded == total and meta['fps'] == fps
    assert sha(movie) == manifest['video_sha256']
    assert all(len(set(row['step_by_level'])) == 1 for row in timeline)
    sheet.save(out / 'decoded_contact_sheet.jpg')
    (out / 'media_check.json').write_text(json.dumps(dict(passed=True, decoded_frames=decoded,
        fps=fps, width=width, height=height, seconds=decoded/fps, video_sha256=sha(movie),
        synchronized_step_ids=True), indent=2))
    print(f'{run.name}: complete and decoded', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite', type=Path, nargs='?')
    p.add_argument('--run', type=Path, help='Render one completed three-level run')
    p.add_argument('--render-only', action='store_true', help='Verify saved tracks and media without requiring a simulation audit')
    p.add_argument('--shirt', action='store_true', help='Use garment title and public L1/L2/L3 labels')
    a = p.parse_args()
    if a.run:
        if a.suite:p.error('Choose --run or suite, not both')
        render(a.run, audit_required=not a.render_only, garment=a.shirt)
        return
    if not a.suite:p.error('A suite or --run is required')
    assert json.loads((a.suite / 'suite.json').read_text())['completed']
    for tag in ('mu0', 'mu03', 'mu10'):
        render(a.suite / tag)


if __name__ == '__main__':
    main()
