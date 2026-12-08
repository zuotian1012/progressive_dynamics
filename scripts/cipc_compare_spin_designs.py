"""Render completed coarse design trials, with side and overhead geometry views."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
from cipc_report_paper_demos import Scene,label,audit


def main():
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if len(a.runs)!=3:p.error('Three design trials required')
    a.output.mkdir(parents=True,exist_ok=True);items=[]
    for run in a.runs:
        m=json.loads((run/'run.json').read_text());r=m['levels'][0]
        if not r['completed']:raise ValueError('Complete coarse trajectory required')
        checked=audit(run,m)
        if not checked['passed']:raise ValueError('Audit failed')
        scene=Scene(run,0);scene.edge_pattern=True
        items.append((m,scene))
    duration=min(m['parameters']['steps']*m['parameters']['dt'] for m,_ in items)
    timeline=[];cache=None;fps=30;total=round((2+4*duration)*fps);gif=[]
    def render(t):
        nonlocal cache
        steps=tuple(round(t/m['parameters']['dt']) for m,_ in items)
        if cache is not None and cache[0]==steps:return cache[1].copy()
        im=Image.new('RGB',(1280,800),'#e9e9e1');d=ImageDraw.Draw(im)
        label(d,(24,15),'旋转缠绕 / 粗层动作试验',27)
        for j,((m,s),step) in enumerate(zip(items,steps)):
            pars=m['parameters'];ratio=pars.get('cloth_size',.96)/(2*pars.get('sphere_radius',.28))
            im.paste(s.render(step,426,330,elevation=15),(j*426,102))
            im.paste(s.render(step,426,310,elevation=78),(j*426,436))
            d=ImageDraw.Draw(im)
            axis='竖轴' if pars.get('spin_axis','z')=='z' else '横轴'
            label(d,(j*426+16,62),f'{axis} · 布/球径 {ratio:.2f} · {pars.get("spin_speed",4.):g} rad/s',17)
            label(d,(j*426+16,86),f'{len(s.x[0])} 顶点 · dt={pars["dt"]:g}s',14)
            if s.x[step,:,2].max()<pars.get('sphere_height',.52)-.8:
                label(d,(j*426+24,390),'布料已离球并落出画面',17)
        label(d,(24,762),f't = {t:.2f}s · 0.25× 慢放 · 动作筛选，尚非缠绕成片',17)
        label(d,(840,762),'上：侧视 / 下：俯视 · 金边为材质',17)
        cache=(steps,im);return im.copy()
    sheet=Image.new('RGB',(1280,1600))
    sheet.paste(render(2), (0,0));sheet.paste(render(duration),(0,800));sheet.save(a.output/'design_contact_sheet.jpg')
    video=a.output/'spin_design_comparison.mp4'
    with imageio.get_writer(video,fps=fps,codec='libx264',macro_block_size=2,ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for i in range(total):
            t=min(duration,max(0.,(i/fps-1)/4));im=render(t);writer.append_data(np.asarray(im))
            timeline.append(dict(frame=i,physical_time=t))
            if i%12==0:gif.append(im.resize((768,480)))
            if i%120==0:print(f'Rendered {i}/{total}',flush=True)
    gif[0].save(a.output/'comparison.gif',save_all=True,append_images=gif[1:],duration=400,loop=0)
    (a.output/'manifest.json').write_text(json.dumps(dict(frames=total,fps=fps,physical_seconds=duration,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
        geometry='Exact saved coarse cloth and obstacle geometry, side/overhead views; gold hem is vertex color only. No physical floor.',
        runs=[str(run.resolve()) for run in a.runs],timeline=timeline),indent=2))


if __name__=='__main__':main()
