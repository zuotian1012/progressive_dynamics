"""Audit native curtain trajectories and render exact saved mesh states."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import ipctk
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
from cipc_run_curtain import target
from progressive.prolongation import frames
from render_shirt_cinematic import normals,depth_map,box,LB
from cipc_studio_raster import studio_raster

def text(d,xy,s,size=22):d.text(xy,s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill='#233e45')

def audit(run,m):
    ipctk.set_num_threads(2);result=[];dt=m['parameters']['dt']
    for r in m['levels']:
        k=r['level'];mesh=np.load(run/f'assets/mesh_{k}.npz');rest=mesh['vertices'];f=mesh['faces'].astype(np.int32);pins=mesh['pins']
        x=np.load(run/f'L{k}/positions.npy',mmap_mode='r')[:r['completed_steps']+1]
        edges=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
        cm=ipctk.CollisionMesh(rest,edges,f);inv=frames(rest,f)[2]
        intersections=[];stretch=0.;err=0.
        for i,pos in enumerate(x):
            if not np.isfinite(pos).all():raise ValueError('Nonfinite state')
            if ipctk.has_intersections(cm,pos):intersections.append(i)
            tri=pos[f];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
            stretch=max(stretch,float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max()))
            err=max(err,float(np.max(np.abs(pos[pins]-target(rest,i*dt)[pins]))))
        counters=np.loadtxt(run/f'L{k}/raw/counter.txt',ndmin=2)[:r['completed_steps']]
        residual=np.loadtxt(run/f'L{k}/raw/residual.txt',ndmin=2);cursor=0
        for i,row in enumerate(r['steps']):
            n=int(counters[i,0]);group=residual[cursor:cursor+n];cursor+=n
            if n!=row['newton_iterations'] or not np.allclose(group[-3:,-1],row['last_three_residuals'],atol=0,rtol=0):raise ValueError('Native log mismatch')
        history=all(s['three_actual_residuals_below_tolerance'] for s in r['steps'])
        result.append(dict(level=k,vertices=len(rest),steps=len(x)-1,intersections=intersections,
            maximum_stretch=stretch,boundary_error=err,min_height=float(x[:,:,2].min()),
            native_history_below_tolerance=history,maximum_contacts=int(counters[:,1].max()),
            maximum_newton=int(counters[:,0].max()),proxy_hessian_calls=r['proxy_evaluations'][2],
            passed=not intersections and stretch<m['material']['strain_limit'] and err<1e-5 and r['proxy_evaluations'][2]==0,
            positions_sha256=hashlib.sha256((run/f'L{k}/positions.npy').read_bytes()).hexdigest()))
    report=dict(passed=all(q['passed'] for q in result),run_completed=m['completed'],levels=result,
        scope='Saved-state self-intersection, principal stretch, moving boundary and native logs; not independent continuous CCD certification.')
    (run/('audit.json' if m['completed'] else 'audit_prefix.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True);return report

class Scene:
    def __init__(self,run,k):
        self.x=np.load(run/f'L{k}/positions.npy',mmap_mode='r');m=np.load(run/f'assets/mesh_{k}.npz')
        self.f=m['faces'].astype(np.int32);self.pins=m['pins'];self.cache=None
    def render(self,step,w,h):
        key=step,w,h
        if self.cache is not None and self.cache[0]==key:return self.cache[1].copy()
        size=(w,h);w=int(w*1.5);h=int(h*1.5)
        xs=[];fs=[];ns=[];cs=[];ks=[];offset=0
        def add(x,f,col,kind):
            nonlocal offset
            xs.append(x);fs.append(f+offset);ns.append(normals(x,f));cs.append(np.tile(col,(len(x),1)));ks.append(np.full(len(f),kind,np.int32));offset+=len(x)
        add(np.asarray(self.x[step]),self.f,[43.,137.,126.],0)
        rail,rf=box([-.67,-.009,1.10],[.67,.009,1.12]);add(rail,rf,[100.,112.,117.],1)
        for pin in self.x[step,self.pins]:
            lo=pin+[-.009,-.012,-.006];hi=pin+[.009,.012,.025]
            v,f=box(lo,hi);add(v,f,[203.,158.,81.],1)
            v,f=box([pin[0]-.002,-.002,pin[2]+.02],[pin[0]+.002,.002,1.10]);add(v,f,[132.,137.,132.],1)
        x=np.concatenate(xs);f=np.concatenate(fs);uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768;shadow=depth_map(uv,f)
        add(np.array([[-80,-80,0],[80,-80,0],[80,80,0],[-80,80,0.]]),np.array([[0,1,2],[0,2,3]],np.int32),[232.,230.,219.],2)
        x=np.concatenate(xs);f=np.concatenate(fs);uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768
        az,el=np.deg2rad([-76,10]);view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        p=(x-[0,0,.57])@np.column_stack((right,up,view));span=1.52 if size[0]>700 else 2.1
        p[:,0]=w*.5+p[:,0]*h/span;p[:,1]=h*.54-p[:,1]*h/span
        im=Image.fromarray(studio_raster(p,x,np.concatenate(ns),f,np.concatenate(cs),np.concatenate(ks),uv,shadow,view,w,h)).resize(size,Image.Resampling.LANCZOS)
        self.cache=(key,im);return im.copy()

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--film',action='store_true');p.add_argument('--preview',action='store_true');a=p.parse_args()
    m=json.loads((a.run/'run.json').read_text());out=a.run/'film';out.mkdir(exist_ok=True)
    checked=None if a.preview else audit(a.run,m)
    k=m['levels'][-1]['level'];s=Scene(a.run,k);count=m['levels'][-1]['completed_steps'];dt=m['parameters']['dt']
    for step in sorted({0,min(round(2/dt),count),count}):
        im=s.render(step,1280,720);d=ImageDraw.Draw(im);text(d,(36,26),'幕 / GATHER & RELEASE',30)
        text(d,(38,72),f'L{k} · {len(s.x[0])} 顶点 · t = {step*dt:.2f}s',18)
        if not m['completed']:text(d,(38,677),'粗层预览 · 三层仿真尚未完成',18)
        im.save(out/f'preview_L{k}_{step:03}.png')
    if not a.film:return
    if not m['completed'] or not checked['passed'] or len(m['levels'])!=3:raise ValueError('Complete audited three-level run required')
    if abs(count*dt-4)>1e-9:raise ValueError('Film timeline requires the complete four-second action')
    scenes=[Scene(a.run,j) for j in range(3)];fps=30;timeline=[];gif=[]
    with imageio.get_writer(out/'curtain_720p.mp4',fps=fps,codec='libx264',macro_block_size=2,ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for i in range(570):
            t=i/fps
            if t<1:step=0;phase='opening'
            elif t<9:step=min(count,round((t-1)*.5/dt));phase='motion'
            elif t<17:step=min(count,round((t-9)*.5/dt));phase='comparison'
            else:step=count;phase='final_hold'
            if phase=='comparison':
                im=Image.new('RGB',(1280,720),'#e9e9e1')
                for j,scene in enumerate(scenes):im.paste(scene.render(step,426,550),(j*426,105))
                d=ImageDraw.Draw(im);text(d,(36,24),'同一物理时刻 / 三层同步',28)
                for j,scene in enumerate(scenes):text(d,(28+j*426,83),f'L{j} · {len(scene.x[0]):,} 顶点',18)
            else:
                im=scenes[-1].render(step,1280,720);d=ImageDraw.Draw(im)
                text(d,(36,26),'幕 / GATHER & RELEASE',30);text(d,(38,72),'PROGRESSIVE DYNAMICS · NATIVE C-IPC',16)
            text(d,(38,679),f't = {step*dt:.2f}s · '+('定格' if phase in ('opening','final_hold') else '0.5× 慢放'),17)
            text(d,(845,679),'五点运动约束 · 原始仿真网格',16)
            writer.append_data(np.asarray(im));timeline.append(dict(frame=i,step=step,section=phase))
            if phase=='motion' and i%6==0:gif.append(im.resize((768,432)))
            if i%120==0:print(f'Rendered {i}/570',flush=True)
    gif[0].save(out/'curtain.gif',save_all=True,append_images=gif[1:],duration=200,loop=0)
    (out/'render_manifest.json').write_text(json.dumps(dict(completed=True,frames=570,fps=fps,seconds=19,
        physical_seconds=count*dt,geometry='Exact saved cloth positions, smooth shading normals only; rail and hangers decorative, five cloth points are actual DBCs; decorative floor has no collision.',
        run_sha256=hashlib.sha256((a.run/'run.json').read_bytes()).hexdigest(),video_sha256=hashlib.sha256((out/'curtain_720p.mp4').read_bytes()).hexdigest(),timeline=timeline),indent=2))

if __name__=='__main__':main()
