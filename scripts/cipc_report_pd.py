"""Audit and render accepted C-IPC PD trajectories, including incomplete prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import ipctk
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from progressive.prolongation import frames
from scripts.report_bunny_ground_fine import rasterize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--accepted-prefix',action='store_true')
    p.add_argument('--frames',type=int,default=31)
    a=p.parse_args();run=a.run;meta=json.loads((run/'run.json').read_text())
    if not meta['completed'] and not a.accepted_prefix:raise ValueError('Incomplete run; explicitly request --accepted-prefix')
    out=run/('report' if meta['completed'] else 'report_prefix');out.mkdir(exist_ok=True)
    ipctk.set_num_threads(2)
    for source,digest in meta['inputs_sha256'].items():
        path=a.assets/Path(source).name
        if path.exists() and path.suffix in ('.npz','.npy'):
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed input {path}')
    bunny=np.load(a.assets/'bunny.npz');bv,bf=bunny['vertices'],bunny['faces']
    scene=json.loads((a.assets/'scene.json').read_text()) if (a.assets/'scene.json').exists() else {}
    has_ground=scene.get('ground_enabled',False)
    dt=meta['parameters']['dt'];limit=meta['parameters']['strain_limit'];tol=meta['parameters']['tolerance']
    levels=[];audits=[]
    for entry in meta['levels']:
        k,count=entry['level'],entry['completed_steps']
        if count<1:continue
        mesh=np.load(a.assets/f'mesh_{k}.npz');rest,f=mesh['vertices'],mesh['faces']
        x=np.load(run/f'L{k}/positions.npy',mmap_mode='r')[:count+1]
        if not np.isfinite(x).all():raise ValueError(f'Nonfinite accepted states L{k}')
        steps=entry['steps'];counters=np.loadtxt(run/f'L{k}/raw/counter.txt',ndmin=2)[:count]
        native_stretch=np.loadtxt(run/f'L{k}/raw/stretch.txt',ndmin=2)[:count,0]
        if len(steps)!=count or len(counters)!=count or len(native_stretch)!=count:raise ValueError('Incomplete native logs')
        if any(not s['converged'] or s['preview_stop'] for s in steps):
            raise ValueError('Invalid accepted-step status')
        if any(int(counters[i,0])!=s['newton_iterations'] for i,s in enumerate(steps)):
            raise ValueError('Native Newton counts disagree')
        residuals=np.loadtxt(run/f'L{k}/raw/residual.txt',ndmin=2)
        cursor=0
        for i,s in enumerate(steps):
            amount=int(counters[i,0]);group=residuals[cursor:cursor+amount];cursor+=amount
            if (len(group)!=amount or not np.array_equal(group[:,0],np.arange(1,amount+1))
                    or not np.allclose(group[-3:,-1],s['last_three_residuals'],rtol=0,atol=0)):
                raise ValueError(f'Native residual log mismatch L{k} step {i+1}')
        _,_,inv,_=frames(rest,f)
        all_faces=np.vstack((f,bf+len(rest)))
        edges=np.unique(np.sort(np.vstack((all_faces[:,[0,1]],all_faces[:,[1,2]],all_faces[:,[2,0]])),axis=1),axis=0)
        collision=ipctk.CollisionMesh(np.vstack((rest,bv)),edges.astype(np.int32),all_faces.astype(np.int32))
        intersections=[];stretch=[]
        for step,points in enumerate(x):
            tri=points[f];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
            stretch.append(float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max()))
            if ipctk.has_intersections(collision,np.vstack((points,bv))):intersections.append(step)
        contact=np.flatnonzero(counters[:,1]>0)+1
        speed=np.linalg.norm(np.diff(x,axis=0)/dt,axis=2)
        audit=dict(level=k,vertices=len(rest),accepted_steps=count,physical_seconds=count*dt,
            first_contact_step=int(contact[0]) if len(contact) else None,
            first_contact_time=float(contact[0]*dt) if len(contact) else None,
            maximum_native_contacts=int(counters[:,1].max()),
            maximum_principal_stretch=max(stretch),maximum_native_stretch=float(native_stretch.max()),strain_limit=limit,
            intersection_frames=intersections,maximum_speed_m_s=float(speed.max()),
            maximum_newton_iterations=int(counters[:,0].max()),
            worst_accepted_residual=max(max(s['last_three_residuals']) for s in steps),
            final_height_range=[float(x[-1,:,2].min()),float(x[-1,:,2].max())],
            final_vertices_below_bunny_top=int(np.count_nonzero(x[-1,:,2]<bv[:,2].max())),
            numerical_checks_passed=bool(not intersections and max(stretch)<limit),
            solve_seconds=sum(s['seconds'] for s in steps))
        audits.append(audit);levels.append((k,x,f,rest,counters,np.asarray(stretch)))
        print(json.dumps(audit),flush=True)
    audit=dict(run_completed=meta['completed'],method=meta['method'],levels=audits,
        scope='All accepted frames: finite coordinates, independent IPC Toolkit static triangle-intersection checks (cloth + obstacle + self), native residual/count checks and double-precision principal stretches. Not continuous-path CCD certification.',
        no_ground_plane=not has_ground,independent_checker='ipctk '+getattr(ipctk,'__version__','unknown'))
    if len(levels)>1:
        from scripts.cipc_pd import load_hierarchy
        hierarchy=load_hierarchy(a.assets,len(levels))
        audit['adjacent_layer_difference']=[]
        for i in range(1,len(levels)):
            low,high=levels[i-1][1],levels[i][1]
            rms=[float(np.sqrt(np.mean(np.sum((high[t]-hierarchy.adjacent[i-1].position(low[t]))**2,axis=1))))
                 for t in range(min(len(low),len(high)))]
            audit['adjacent_layer_difference'].append(dict(lower=i-1,upper=i,maximum_rms_m=max(rms),final_rms_m=rms[-1]))
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    if not levels:raise ValueError('No accepted trajectory to render')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for k,x,f,rest,counters,stretch in levels:
        t=np.arange(len(x))*dt
        axes[0].plot(t,stretch,label=f'L{k}');axes[1].plot(t[1:],counters[:,1],label=f'L{k}')
        axes[2].plot(t[1:],counters[:,0],label=f'L{k}')
    axes[0].axhline(limit,color='red',ls='--');axes[0].set_title('Maximum principal stretch')
    axes[1].set_title('Native active contact constraints');axes[2].set_title('Newton iterations')
    for ax in axes:ax.set_xlabel('Time (s)');ax.legend();ax.grid(alpha=.25)
    fig.savefig(out/'metrics.png',dpi=150);plt.close(fig)
    common=min(len(v[1]) for v in levels)-1
    selected=np.unique(np.linspace(0,common,min(a.frames,common+1)).astype(int))
    view=np.array([1.3,-2.0,1.0]);view/=np.linalg.norm(view)
    right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
    basis=np.column_stack((right,up,view))
    framing_bv=bv
    if has_ground and scene.get('parts'):
        framing_bv=np.vstack([bv[p['vertex_start']:p['vertex_start']+p['vertices']]
                             for p in scene['parts'] if p['name']!='floor'])
    bounds=np.vstack([framing_bv]+[x.reshape(-1,3) for _,x,*_ in levels])@basis
    low=bounds[:,:2].min(0);high=bounds[:,:2].max(0);center=(low+high)/2
    size=max(high[0]-low[0],(high[1]-low[1])*1.05)*1.13
    low=center-[size/2,size/2];high=center+[size/2,size/2]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    images=[];snapshots={}
    light=np.array([-.3,-.5,1]);light/=np.linalg.norm(light)
    for step in selected:
        im=Image.new('RGB',(620*len(levels),690),'#eef0f2');draw=ImageDraw.Draw(im)
        for panel,(k,x,f,rest,*_) in enumerate(levels):
            tri=np.vstack((x[step][f],bv[bf]));n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)
            base=np.vstack((np.tile([.23,.55,.78],(len(f),1)),np.tile([.63,.66,.69],(len(bf),1))))
            colors=base*(.55+.45*np.abs(n@light))[:,None]
            rgba=rasterize(tri@basis,colors,low,high,600,600)
            surface=Image.fromarray(rgba).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            im.paste(surface,(panel*620+10,65),surface)
            draw.text((panel*620+18,12),f'C-IPC PD · L{k} · {len(rest):,} 顶点',font=font,fill='#152738')
            draw.text((panel*620+18,39),f'物理时间 {step*dt:.2f} s  |  接受帧 {step}/{len(x)-1}',font=small,fill='#465768')
        draw.text((18,667),'原始仿真网格 · '+('含底座与地板' if has_ground else '无地板')+' · 0.1× 慢放'+(' · 未完成轨迹前缀' if not meta['completed'] else ''),font=small,fill='#465768')
        images.append(im)
        if step in (selected[0],selected[len(selected)//2],selected[-1],*[round(t/dt) for t in (.14,.2,.3,.4,.5,.6)]):
            snapshots[step]=im.copy()
    durations=[max(20,int((selected[min(i+1,len(selected)-1)]-s)*dt*10000)) for i,s in enumerate(selected)]
    durations[-1]=800
    images[0].save(out/'trajectory.gif',save_all=True,append_images=images[1:],duration=durations,loop=0)
    images[-1].save(out/'final.png')
    for step,im in snapshots.items():im.save(out/f'frame_{step:03}.png')
    print(f'Report: {out}',flush=True)


if __name__=='__main__':main()
