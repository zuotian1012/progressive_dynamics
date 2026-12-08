"""Exact-surface local cutaway closeups of the three needle-contact trajectories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from cipc_report_paper_demos import label
from render_shirt_cinematic import normals
from cipc_studio_raster import studio_raster


SHOTS=[
    dict(name='needle_tip',title='针尖接触 · 首次撞击',center=[0,0,.25],half=[.022,.022,.040],span=.075,
         start=14,end=34,elevation=-25,azimuth=-65,scale_mm=10),
    dict(name='between_needles',title='针间下垂 · 局部网格差异',center=[0,0,.225],half=[.115,.115,.065],span=.35,
         start=30,end=200,elevation=-20,azimuth=-65,scale_mm=50),
    dict(name='sliding',title='拖动滑离 · 同一根针附近',center=[.24,0,.245],half=[.058,.058,.075],span=.19,
         start=200,end=310,elevation=-20,azimuth=-65,scale_mm=20),
]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def clipped(x,f,ns,lo,hi):
    """Clip original triangles to a box; interpolated normals affect shading only."""
    tri=x[f];keep=np.all(tri.max(1)>=lo,axis=1)&np.all(tri.min(1)<=hi,axis=1)
    faces=f[keep];vertices=[];normal=[];result=[];barys=[]
    for face in faces:
        poly=[np.r_[x[idx],ns[idx],np.eye(3)[j]] for j,idx in enumerate(face)]
        for axis in range(3):
            for bound,sign in ((lo[axis],1),(hi[axis],-1)):
                previous=poly[-1] if poly else None;dest=[]
                for current in poly:
                    dp=sign*(previous[axis]-bound);dc=sign*(current[axis]-bound)
                    if (dp>=0)!=(dc>=0):
                        t=dp/(dp-dc);dest.append(previous+t*(current-previous))
                    if dc>=0:dest.append(current)
                    previous=current
                poly=dest
        if len(poly)<3:continue
        base=len(vertices)
        vertices.extend([v[:3] for v in poly]);normal.extend([v[3:6] for v in poly]);barys.extend([v[6:] for v in poly])
        result.extend((base,base+j,base+j+1) for j in range(1,len(poly)-1))
    return np.array(vertices).reshape(-1,3),np.array(result,dtype=np.int32).reshape(-1,3),np.array(normal).reshape(-1,3),np.array(barys).reshape(-1,3)


class Patch:
    def __init__(self,run,k):
        self.x=np.load(run/f'L{k}/positions.npy',mmap_mode='r')
        self.ox=np.load(run/f'L{k}/obstacle_positions.npy',mmap_mode='r')
        self.f=np.load(run/f'assets/mesh_{k}.npz')['faces'].astype(np.int32)
        self.bf=np.load(run/'assets/obstacle.npz')['faces'].astype(np.int32)
        self.bn=normals(self.ox[0],self.bf)

    def render(self,step,shot,w=640,h=780):
        center=np.array(shot['center']);half=np.array(shot['half']);lo=center-half;hi=center+half
        cx,cf,cn,cb=clipped(self.x[step],self.f,normals(self.x[step],self.f),lo,hi)
        bx,bf,bn,bb=clipped(self.ox[step],self.bf,self.bn,lo,hi)
        x=np.vstack((cx,bx));f=np.vstack((cf,bf+len(cx)))
        ns=np.vstack((cn,bn));colors=np.vstack((np.tile([43.,137.,126.],(len(cx),1)),np.tile([205.,144.,65.],(len(bx),1))))
        kinds=np.r_[np.zeros(len(cf),np.int32),np.ones(len(bf),np.int32)]
        az,el=np.deg2rad([shot['azimuth'],shot['elevation']]);view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        ww,hh=int(w*1.25),int(h*1.25)
        p=(x-center)@np.column_stack((right,up,view));p[:,0]=ww*.5+p[:,0]*hh/shot['span'];p[:,1]=hh*.5-p[:,1]*hh/shot['span']
        im=Image.fromarray(studio_raster(p,x,ns,f,colors,kinds,np.zeros_like(x),np.zeros((2,2)),view,ww,hh,True,np.vstack((cb,bb))))
        return im.resize((w,h),Image.Resampling.LANCZOS)


def frame(patches,step,shot):
    im=Image.new('RGB',(1920,1080),'#e9eceb')
    for k,patch in enumerate(patches):im.paste(patch.render(step,shot),(k*640,190))
    d=ImageDraw.Draw(im)
    label(d,(34,22),shot['title']+' · 三层同步特写',36)
    label(d,(36,76),'布面下方视角 · 局部裁切，切边不是撕裂 · 细线为原始三角网格 · 无几何细分',24)
    for k,patch in enumerate(patches):
        label(d,(30+k*640,130),f'L{k} · {len(patch.x[0]):,} 顶点',29)
        length=shot['scale_mm']/1000*780/shot['span']
        d.line((35+k*640,932,35+k*640+length,932),fill='#233e45',width=3)
        for px in (35+k*640,35+k*640+length):d.line((px,926,px,938),fill='#233e45',width=2)
        label(d,(35+k*640,942),f'{shot["scale_mm"]} mm',19)
    label(d,(35,1024),f't = {step*.01:.2f} s · 绿色：布料 / 金色：针 · 2 mm 针径',24)
    label(d,(1180,1024),'三层取景位置、比例与时刻一致',24)
    return im


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--preview',action='store_true');a=p.parse_args()
    run=a.run.resolve();m=json.loads((run/'run.json').read_text());audit=json.loads((run/'audit.json').read_text())
    assert m['completed'] and audit['passed']
    for r in m['levels']:
        for name in ('positions','obstacle_positions'):assert sha(run/f'L{r["level"]}/{name}.npy')==r[name+'_sha256']
    patches=[Patch(run,k) for k in range(3)];out=run/'contact_closeups';out.mkdir(exist_ok=True)
    for shot,step in zip(SHOTS,[20,160,270]):frame(patches,step,shot).save(out/f'{shot["name"]}.png')
    if a.preview:return
    fps=25;timeline=[];gif=[];movie=out/'contact_closeups_three_levels_1080p.mp4'
    with imageio.get_writer(movie,fps=fps,codec='libx264',macro_block_size=2,
        ffmpeg_params=['-crf','17','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for shot in SHOTS:
            # First impact gets 0.125x playback; other shots use 0.25x.
            repeat=2 if shot['name']=='needle_tip' else 1
            for step in range(shot['start'],shot['end']+1):
                im=frame(patches,step,shot);n=25 if step in (shot['start'],shot['end']) else repeat
                for _ in range(n):writer.append_data(np.asarray(im));timeline.append(dict(shot=shot['name'],step=step))
                if (step-shot['start'])%5==0:gif.append(im.resize((960,540)))
            print('Finished',shot['name'],flush=True)
    reader=imageio.get_reader(movie);decoded=0
    for im in reader:assert im.shape==(1080,1920,3);decoded+=1
    reader.close();assert decoded==len(timeline)
    gif[0].save(out/'contact_closeups.gif',save_all=True,append_images=gif[1:],duration=200,loop=0)
    (out/'render_manifest.json').write_text(json.dumps(dict(completed=True,shots=SHOTS,fps=fps,frames=decoded,
        seconds=decoded/fps,timeline=timeline,run_sha256=sha(run/'run.json'),video_sha256=sha(movie),
        geometry='Original triangle surfaces clipped to a shared world-space box. Clipping does not change simulation. Interpolated normals only; no surface smoothing/subdivision. Gold is display-only needle color.'),indent=2))
    print('Verified',decoded,'frames',flush=True)


if __name__=='__main__':main()
