"""Render original accepted C-IPC states; smooth normals, never smooth geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
from render_shirt_cinematic import normals,depth_map,LB
from cipc_studio_raster import studio_raster as raster

FONT='C:/Windows/Fonts/msyh.ttc'
def label(draw,xy,text,size=22,color='#243a43'):
    draw.text(xy,text,font=ImageFont.truetype(FONT,size),fill=color)


class Stage:
    def __init__(self,run,assets,level):
        self.x=np.load(run/f'L{level}/positions.npy',mmap_mode='r')
        self.f=np.load(assets/f'mesh_{level}.npz')['faces'].astype(np.int32)
        self.parts=[(name,np.load(assets/f'stage_{name}.npz')) for name in ('bunny','pedestal','floor')]
        self.cache=None;self.image_cache=None

    def geometry(self,step):
        if self.cache is not None and self.cache[0]==step:return self.cache[1]
        xs=[];fs=[];ns=[];cs=[];ks=[];offset=0
        def add(x,f,c,k,flat=False):
            nonlocal offset
            if flat:x=x[f].reshape(-1,3);f=np.arange(len(x),dtype=np.int32).reshape(-1,3)
            xs.append(x);fs.append(f+offset);ns.append(normals(x,f));cs.append(np.tile(c,(len(x),1)))
            ks.append(np.full(len(f),k,np.int32));offset+=len(x)
        add(np.asarray(self.x[step]),self.f,[196.,91.,57.],0)
        for name,m in self.parts:
            if name=='floor':continue
            add(m['vertices'],m['faces'].astype(np.int32),[218.,216.,200.] if name=='bunny' else [77.,91.,98.],1 if name=='bunny' else 2,name=='pedestal')
        x=np.concatenate(xs);f=np.concatenate(fs)
        uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768
        shadow=depth_map(uv,f)
        floor=self.parts[-1][1];floor_x=floor['vertices'].copy()
        # Extend the studio backdrop beyond the physical floor boundary only.
        # Cloth remains well inside the original 4 m x 4 m collision floor.
        floor_x[:,:2]*=4
        add(floor_x,floor['faces'].astype(np.int32),[228.,226.,216.],2)
        x=np.concatenate(xs);f=np.concatenate(fs);uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768
        result=x,f,np.concatenate(ns),np.concatenate(cs),np.concatenate(ks),uv,shadow
        self.cache=(step,result);return result

    def render(self,step,width,height,az=-60,elev=30):
        key=(step,width,height,az,elev)
        if self.image_cache is not None and self.image_cache[0]==key:return self.image_cache[1].copy()
        target=(width,height);width=int(width*1.5);height=int(height*1.5)
        x,f,n,c,k,uv,shadow=self.geometry(step)
        az,el=np.deg2rad([az,elev]);view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        p=(x-np.array([0,0,.22]))@np.column_stack((right,up,view))
        p[:,0]=width*.5+p[:,0]*height/1.55;p[:,1]=height*.49-p[:,1]*height/1.55
        image=Image.fromarray(raster(p,x,n,f,c,k,uv,shadow,view,width,height)).resize(target,Image.Resampling.LANCZOS)
        self.image_cache=(key,image)
        return image.copy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--preview',action='store_true');a=p.parse_args()
    m=json.loads((a.run/'run.json').read_text());out=a.run/'film';out.mkdir(exist_ok=True)
    if not a.preview:
        audit=json.loads((a.run/'report/audit.json').read_text())
        if not m['completed'] or not all(v['numerical_checks_passed'] for v in audit['levels']):raise ValueError('Completed audited trajectory required')
        if len(m['levels'])!=2:raise ValueError('Two levels required')
    levels=[q['level'] for q in m['levels']]
    scenes=[Stage(a.run,a.assets,k) for k in levels]
    count=min(q['completed_steps'] for q in m['levels']);dt=m['parameters']['dt']
    W,H,FPS=1280,720,30
    for step in sorted({0,min(30,count),count}):
        im=scenes[-1].render(step,W,H,elev=12 if step==0 else 30);d=ImageDraw.Draw(im)
        label(d,(38,24),'布落 / BUNNY DRAPE',30)
        label(d,(40,68),f'原生 C-IPC · PD  |  L{levels[-1]}  |  t = {step*dt:.2f} s',18)
        if not m['completed']:label(d,(40,675),'构图预览 · 仿真尚未完成',18)
        im.save(out/f'preview_{step:03}.png')
    if a.preview:return
    duration=count*dt;play=duration/.1;compare=duration/.2;total=1+play+3+compare
    timeline=[];gif=[];path=out/'bunny_drape_720p.mp4'
    with imageio.get_writer(path,fps=FPS,codec='libx264',macro_block_size=2,
        ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart']) as writer:
        for i in range(round(total*FPS)):
            t=i/FPS
            if t<1:step=0;section='opening';az=-60
            elif t<1+play:step=min(count,round((t-1)*.1/dt));section='motion';az=-60
            elif t<4+play:
                step=count;section='final_orbit';u=(t-1-play)/3;az=-60+30*u*u*(3-2*u)
            else:step=min(count,round((t-4-play)*.2/dt));section='comparison';az=-60
            u=min(1.,step*dt/.25);elev=12+18*u*u*(3-2*u) if section in ('opening','motion') else 30
            if section=='comparison':
                im=Image.new('RGB',(W,H),'#edeFEE')
                for j,s in enumerate(scenes):
                    panel=s.render(step,640,580,az=az);im.paste(panel,(640*j,98))
                d=ImageDraw.Draw(im);label(d,(38,24),'同一时刻 · 两层同步',28)
                for j,s in enumerate(scenes):label(d,(38+j*640,78),f'L{j} · {len(s.x[0]):,} 顶点',18)
                speed='0.2× 慢放'
            else:
                im=scenes[-1].render(step,W,H,az=az,elev=elev);d=ImageDraw.Draw(im)
                label(d,(38,24),'布落 / BUNNY DRAPE',30)
                label(d,(40,68),'PROGRESSIVE DYNAMICS · NATIVE C-IPC',16)
                speed='末帧定格 · 环绕镜头' if section=='final_orbit' else '初态定格' if section=='opening' else '0.1× 慢放'
            label(d,(40,681),f't = {step*dt:.2f} s  /  {speed}',17)
            label(d,(865,681),'原始仿真几何 · 当前层 Hessian',16)
            writer.append_data(np.asarray(im));timeline.append(dict(frame=i,step=step,section=section,elevation=elev,azimuth=az))
            if i%6==0 and section=='motion':gif.append(im.resize((768,432),Image.Resampling.LANCZOS))
            if i%90==0:print(f'Rendered {i}/{round(total*FPS)}',flush=True)
    gif[0].save(out/'bunny_drape.gif',save_all=True,append_images=gif[1:],duration=200,loop=0)
    manifest=dict(completed=True,video=str(path.resolve()),frames=len(timeline),fps=FPS,
        seconds=len(timeline)/FPS,physical_seconds=duration,video_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        run_sha256=hashlib.sha256((a.run/'run.json').read_bytes()).hexdigest(),
        geometry='Exact saved cloth/obstacle states; no vertex smoothing or time interpolation. Smooth shading normals. Studio floor visually extends beyond collision boundary.',
        trajectory_sha256=[hashlib.sha256((a.run/f'L{k}/positions.npy').read_bytes()).hexdigest() for k in levels],timeline=timeline)
    (out/'render_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(path,flush=True)


if __name__=='__main__':main()
