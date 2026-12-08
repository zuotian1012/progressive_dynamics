"""Render synchronized raw saved trajectories, disclosing integrity mismatches."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio
from cipc_report_vertical_plate import Scene, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--levels', type=int, nargs='+', default=[0, 1, 2], choices=[0, 1, 2])
    args = parser.parse_args()
    if len(args.levels) not in (2, 3) or len(set(args.levels)) != len(args.levels):
        parser.error('Select two or three distinct levels')
    run = args.run.resolve()
    scenes = [Scene(run, k) for k in args.levels]
    level_tag = 'L' + ''.join(map(str, args.levels))
    out = run / ('comparison' if args.levels == [0, 1, 2] else 'comparison_' + level_tag)
    out.mkdir(exist_ok=True)
    meta = scenes[0].meta
    count = scenes[0].count
    dt = meta['parameters']['dt']
    sources, mismatches = {}, []
    for k, s in zip(args.levels, scenes):
        assert s.record['completed'] and s.count == count
        assert np.isfinite(s.x).all() and np.isfinite(s.ox).all()
        np.testing.assert_array_equal(s.x[0], s.rest)
        np.testing.assert_array_equal(s.ox, np.broadcast_to(s.bv, s.ox.shape))
        for name in ('positions', 'obstacle_positions'):
            path = run / f'L{k}/{name}.npy'
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = s.record[name + '_sha256']
            sources[str(path.relative_to(run))] = dict(actual_sha256=actual, recorded_sha256=expected)
            if actual != expected:
                mismatches.append(str(path.relative_to(run)))
    # Only the already documented L2 discrepancy is authorized for an explicitly
    # labeled raw-data preview. Unexpected discrepancies must stop rendering.
    if mismatches:
        diagnosis = json.loads((run / 'integrity_diagnostic_L2.json').read_text())
        known = {key.replace('\\', '/'): value['observed_sha256'] for key, value in diagnosis['files'].items()}
        for name in mismatches:
            assert sources[name]['actual_sha256'] == known[name.replace('\\', '/')]

    def frame(step):
        canvas = Image.new('RGB', (1920, 1080), '#edf0ee')
        title = '三层同步对比' if len(scenes) == 3 else 'L0 / L1 同步对比' if args.levels == [0, 1] else level_tag + ' 同步对比'
        scene_title='水平方布落向竖板上缘' if meta['scene']=='horizontal_cloth_vertical_plate' else '竖直方布撞竖板'
        if meta['scene']=='vertical_cloth_ground':scene_title='竖直方布落到水平地面'
        label(canvas, (34, 22), scene_title + ' · ' + title, 34)
        label(canvas, (1330, 27), f't = {step * dt:.2f} / {count * dt:.2f} s', 29)
        draw = ImageDraw.Draw(canvas)
        panel_width = 1920 // len(scenes)
        for panel, (k, scene) in enumerate(zip(args.levels, scenes)):
            left = panel * panel_width
            canvas.paste(scene.render(step, panel_width, 810), (left, 143))
            label(canvas, (left + 28, 77), f'L{k}  /  {len(scene.rest):,} 顶点', 28)
            method = 'PD' if k == 0 else 'VelPro'
            tol = meta['tolerance_by_level'][str(k)]
            label(canvas, (left + 29, 117), f'{method}  ·  Newton 容差 {tol:.0e}', 20)
            if panel:
                draw.line((left, 75, left, 951), fill='#c7d2d1', width=2)
        dimensions='布 1 × 1 m · 地面 3 × 3 m' if meta['scene']=='vertical_cloth_ground' else '布与板均为 1 × 1 m'
        label(canvas, (34, 970), '同一时刻 · 同一相机与比例 · 0.25× 慢放 · '+dimensions, 24)
        if mismatches:
            draw.rounded_rectangle((28, 1010, 1892, 1064), radius=9, fill='#f7e6cd')
            label(canvas, (44, 1021), 'L2 文件哈希与运行记录不一致：展示当前保存轨迹，尚未通过完整验证。', 23)
        else:
            stiffness = meta.get('collision_stiffness_control', {}).get('target_kappa')
            extra = f' · 统一碰撞 κ = {stiffness[0]:.6f}' if stiffness else ''
            if meta['material'].get('no_contact',False):extra = ' · 全部碰撞关闭，允许穿过板子'
            label(canvas, (34, 1024), f'摩擦 μ = {meta["material"]["friction"]:g}{extra} · 直接渲染保存顶点，无几何插值或平滑。', 22)
        return canvas

    fps, speed, hold = 30, .25, 1.
    total = round((2 * hold + count * dt / speed) * fps)
    video = out / f'vertical_plate_{level_tag}_sync_1080p.mp4'
    timeline, gif = [], []
    previous, im = None, None
    with imageio.get_writer(video, fps=fps, codec='libx264', macro_block_size=2,
                            ffmpeg_params=['-crf', '18', '-preset', 'medium', '-threads', '2', '-movflags', '+faststart']) as writer:
        for i in range(total):
            step = min(count, max(0, round((i / fps - hold) * speed / dt)))
            if step != previous:
                im = frame(step)
                previous = step
                if step in (0, 30, 60, 100, 200, 300, count):
                    im.save(out / f'frame_{step:04d}.png')
            writer.append_data(np.asarray(im))
            timeline.append(step)
            if i % 3 == 0:
                gif.append(im.resize((1152, 648), Image.Resampling.LANCZOS))
            if i % 90 == 0:
                print(f'Render {i}/{total}', flush=True)
    assert set(timeline) == set(range(count + 1))
    gif[0].save(out / f'vertical_plate_{level_tag}_sync.gif', save_all=True, append_images=gif[1:], duration=100, loop=0)
    reader = imageio.get_reader(video)
    decoded = 0
    for i, data in enumerate(reader):
        assert data.shape == (1080, 1920, 3)
        if i in (0, 66, 150, total - 1):
            Image.fromarray(data).save(out / f'decoded_{i:04d}.jpg')
        decoded += 1
    reader.close()
    assert decoded == total
    for name, details in sources.items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == details['actual_sha256']
    manifest = dict(levels=args.levels, frames=total, decoded_frames=decoded, fps=fps,
                    resolution=[1920, 1080], physical_seconds=count * dt, playback_speed=speed,
                    source_frames=timeline, all_saved_frames_shown=True, sources=sources,
                    integrity_mismatches=mismatches, integrity_passed=not mismatches,
                    geometry='Exact saved vertices, same camera and scale; no temporal interpolation or geometry smoothing',
                    video_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    (out / 'render_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(video, flush=True)


if __name__ == '__main__':
    main()
