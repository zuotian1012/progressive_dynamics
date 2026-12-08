"""Render and independently audit the accepted L0 needle-bed trajectory."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
from cipc_report_paper_demos import Scene,audit,label


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--film',action='store_true');p.add_argument('--preview',action='store_true');a=p.parse_args()
    m=json.loads((a.run/'run.json').read_text());r=m['levels'][-1];level=r['level'];count=r['completed_steps'];dt=m['parameters']['dt']
    geometry=json.loads((a.run/'assets/scene.json').read_text())
    out=a.run/('film' if level==0 else f'film_L{level}');out.mkdir(exist_ok=True)
    report=None if a.preview else audit(a.run,m)
    s=Scene(a.run,level)
    if m['parameters'].get('drag_distance',0):
        # One camera fits the entire accepted trajectory, including hanging cloth.
        points=np.asarray(s.x[:count+1]).reshape(-1,3)
        lo=np.minimum(points.min(0),s.rest.min(0));hi=np.maximum(points.max(0),s.rest.max(0))
        center=(lo+hi)/2
        az,el=np.deg2rad([-65,22]);view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        vertical=(points-center)@up;horizontal=(points-center)@right
        span=max(2.,2*max(abs(vertical.min()),abs(vertical.max()))/.64,
                 2*max(abs(horizontal.min()),abs(horizontal.max()))/(1.5*.85))
        s.camera=dict(camera_center=center.tolist(),camera_span=float(span))
    sheet=Image.new('RGB',(1280,800),'#e9eceb')
    for i,step in enumerate(np.linspace(0,count,6).astype(int)):
        im=s.render(step,426,360,elevation=22);label(ImageDraw.Draw(im),(14,12),f't = {step*dt:.2f} s',18)
        sheet.paste(im,((i%3)*426,50+(i//3)*365))
    title='针阵落布与两角拖动' if m['parameters'].get('drag_distance',0) else '针阵自由落布'
    label(ImageDraw.Draw(sheet),(20,12),f'{title} · L{level} / {r["vertices"]:,} 顶点 · '+('已完成' if r['completed'] else '已接受轨迹预览'),23)
    sheet.save(out/'contact_sheet.jpg')
    s.render(0,1280,720,elevation=22).save(out/'initial.png')
    if not a.film:return
    if not r['completed'] or report is None or not report['passed']:raise ValueError('Completed audited L0 required for final film')
    gif=[];timeline=[];fps=50
    with imageio.get_writer(out/f'needles_L{level}.mp4',fps=fps,codec='libx264',macro_block_size=2,
        ffmpeg_params=['-crf','19','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for step in range(count+1):
            im=s.render(step,960,640,elevation=22);d=ImageDraw.Draw(im)
            label(d,(24,20),title+f' · C-IPC / {r.get("method","PD")} · L{level}',25)
            label(d,(24,58),f'{r["vertices"]:,} 顶点 · 81 根针 · μ = 0',18)
            label(d,(24,86),f'针径 {geometry["shaft_radius"]*2000:g} mm · 针尖半径 {geometry["tip_radius"]*1000:g} mm · Newton tol = {m["material"]["tolerance"]:g}',16)
            if m['parameters'].get('drag_distance',0):
                start=m['parameters']['drag_start'];end=start+m['parameters']['drag_duration']
                phase='自由落布' if step*dt<=start else '两角沿 +X 平滑拖动' if step*dt<end else '两角保持位置'
                label(d,(24,112),phase,18)
            label(d,(24,604),f't = {step*dt:.2f} s · 0.5× 慢放 · 原始模拟网格',18)
            repeat=25 if step in (0,count) else 1
            for _ in range(repeat):writer.append_data(np.asarray(im));timeline.append(step)
            if step%5==0:gif.append(im.resize((720,480)))
    gif[0].save(out/f'needles_L{level}.gif',save_all=True,append_images=gif[1:],duration=100,loop=0)
    (out/'render_manifest.json').write_text(json.dumps(dict(fps=fps,timeline=timeline,
        physical_seconds=count*dt,geometry='Exact accepted states; smooth shading only. Reference floor is visual only.'),indent=2))


if __name__=='__main__':main()
