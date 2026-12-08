"""Audit exact cloth and obstacle states; render paper-inspired demo films."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import ipctk
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
from cipc_run_paper_demos import obstacle_target
from progressive.prolongation import frames
from render_shirt_cinematic import normals,depth_map,LB
from cipc_studio_raster import studio_raster


def label(d,xy,s,size=22):
    d.text(xy,s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill='#233e45')


def audit(run,m):
    ipctk.set_num_threads(2);result=[];dt=m['parameters']['dt'];ob=np.load(run/'assets/obstacle.npz')
    snapshot=run/'runner_snapshot.py'
    expected=next(v for k,v in m['sources_sha256'].items() if k.endswith('/cipc_run_paper_demos.py'))
    if not snapshot.exists() or hashlib.sha256(snapshot.read_bytes()).hexdigest()!=expected:raise ValueError('Runner snapshot mismatch')
    bv,bf=ob['vertices'],ob['faces']
    for r in m['levels']:
        k=r['level'];mesh=np.load(run/f'assets/mesh_{k}.npz');rest,f=mesh['vertices'],mesh['faces'];count=r['completed_steps']
        if r['completed']:
            for name in ('positions','obstacle_positions'):
                if hashlib.sha256((run/f'L{k}/{name}.npy').read_bytes()).hexdigest()!=r[name+'_sha256']:raise ValueError('Saved trajectory hash mismatch')
        x=np.load(run/f'L{k}/positions.npy',mmap_mode='r')[:count+1];ox=np.load(run/f'L{k}/obstacle_positions.npy',mmap_mode='r')[:count+1]
        af=np.vstack((f,bf+len(rest))).astype(np.int32);edges=np.unique(np.sort(af[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
        cm=ipctk.CollisionMesh(np.vstack((rest,bv)),edges,af);inv=frames(rest,f)[2]
        intersections=[];stretch=0.;err=0.;relative=0.;boundary_ok=True
        for i,pos in enumerate(x):
            world=np.vstack((pos,ox[i]))
            if not np.isfinite(world).all():raise ValueError('Nonfinite saved state')
            if ipctk.has_intersections(cm,world):intersections.append(i)
            tri=pos[f];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
            stretch=max(stretch,float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max()))
            wanted=obstacle_target(bv,m['scene'],i*dt,m['parameters'].get('spin_speed',4.),m['parameters'].get('spin_axis','z'),m['parameters'].get('sphere_height',.52));error_l2=float(np.linalg.norm(ox[i]-wanted))
            err=max(err,float(np.max(np.abs(ox[i]-wanted))))
            displacement=float(np.linalg.norm(wanted-ox[i-1])) if i else 0.
            ratio=error_l2/displacement if displacement>1e-12 else 0.
            relative=max(relative,ratio)
            boundary_ok &= ratio<=.0100001 if displacement>1e-12 else error_l2<1e-8
        counters=np.loadtxt(run/f'L{k}/raw/counter.txt',ndmin=2)[:count];residual=np.loadtxt(run/f'L{k}/raw/residual.txt',ndmin=2);cursor=0
        for i,row in enumerate(r['steps']):
            n=int(counters[i,0]);group=residual[cursor:cursor+n];cursor+=n
            if n!=row['newton_iterations'] or not np.allclose(group[-3:,-1],row['last_three_residuals'],atol=0,rtol=0):raise ValueError('Native log mismatch')
        history=all(s['three_actual_residuals_below_tolerance'] for s in r['steps'])
        q=dict(level=k,vertices=len(rest),steps=count,intersections=intersections,maximum_stretch=stretch,
            boundary_error=err,maximum_boundary_relative_l2=relative,native_history_below_tolerance=history,maximum_contacts=int(counters[:,1].max()),
            maximum_newton=int(counters[:,0].max()),proxy_hessian_calls=r['proxy_evaluations'][2],
            solve_seconds=sum(s['seconds'] for s in r['steps']),final_height_range=[float(x[-1,:,2].min()),float(x[-1,:,2].max())],
            final_centroid=x[-1].mean(0).tolist(),
            passed=bool(not intersections and stretch<m['material']['strain_limit'] and err<.001 and boundary_ok and r['proxy_evaluations'][2]==0),
            positions_sha256=hashlib.sha256((run/f'L{k}/positions.npy').read_bytes()).hexdigest())
        if m['scene']=='basin':q['final_vertices_inside_basin']=int(np.sum((np.linalg.norm(x[-1,:,:2],axis=1)<.44)&(x[-1,:,2]<.33)))
        result.append(q)
    report=dict(passed=all(q['passed'] for q in result),run_completed=m['completed'],levels=result,
        scope='Saved-state cloth/self/obstacle intersections using actual moving geometry, principal stretch, boundary tracking and native residual logs. Not independent continuous CCD certification.')
    for row in m['levels']:
        drag=row.get('drag') or (m.get('drag') if row['level']==0 else None)
        if not drag:continue
        ids=np.array(drag['pins']);capture=np.array(drag['capture_positions'])
        count=row['completed_steps'];track=np.load(run/f'L{row["level"]}/positions.npy',mmap_mode='r')
        errors=[];ratios=[]
        for i in range(round(drag['start']/dt)+1,count+1):
            u=float(np.clip((i*dt-drag['start'])/drag['duration'],0,1))
            target=capture+[drag['distance']*(10*u**3-15*u**4+6*u**5),0,0]
            error=float(np.linalg.norm(track[i,ids]-target));delta=float(np.linalg.norm(target-track[i-1,ids]))
            errors.append(float(np.max(np.abs(track[i,ids]-target))))
            ratios.append(error/delta if delta>1e-12 else (0. if error<1e-8 else float('inf')))
        grip_pass=max(errors,default=0)<.001 and max(ratios,default=0)<=.0100001
        grip=dict(level=row['level'],pins=ids.tolist(),maximum_error_m=max(errors,default=0),
            maximum_relative_l2=max(ratios,default=0),passed=grip_pass,
            final_displacements_m=(track[count,ids]-capture).tolist())
        report.setdefault('grips',[]).append(grip)
        if row['level']==0:report['grip']=grip
        report['passed'] &= grip_pass
    (run/('audit.json' if m['completed'] else 'audit_prefix.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True);return report


class Scene:
    def __init__(self,run,k):
        self.x=np.load(run/f'L{k}/positions.npy',mmap_mode='r');self.ox=np.load(run/f'L{k}/obstacle_positions.npy',mmap_mode='r')
        m=np.load(run/f'assets/mesh_{k}.npz');self.f=m['faces'].astype(np.int32)
        ob=np.load(run/'assets/obstacle.npz');self.bf=ob['faces'].astype(np.int32);self.rest=ob['vertices']
        meta=json.loads((run/'run.json').read_text());self.scene=meta['scene'];self.params=meta['parameters'];self.cache=None
        self.edge_pattern=False
        self.material_rest=m['vertices']
        scene_file=run/'assets/scene.json'
        self.camera=json.loads(scene_file.read_text()).get('visualization',{}) if scene_file.exists() else {}
    def render(self,step,w,h,elevation=None):
        key=step,w,h,elevation,self.edge_pattern
        if self.cache is not None and self.cache[0]==key:return self.cache[1].copy()
        size=(w,h);w=int(w*1.25);h=int(h*1.25);xs=[];fs=[];ns=[];cs=[];ks=[];offset=0
        def add(x,f,col,kind):
            nonlocal offset
            xs.append(x);fs.append(f+offset);ns.append(normals(x,f));cs.append(np.tile(col,(len(x),1)) if np.ndim(col)==1 else col);ks.append(np.full(len(f),kind,np.int32));offset+=len(x)
        cloth_color=[206.,112.,58.] if self.scene=='spin' else [43.,137.,126.]
        if self.edge_pattern:
            uv=(self.material_rest[:,:2]-self.material_rest[:,:2].min(0))/np.ptp(self.material_rest[:,:2],axis=0)
            cloth_color=np.tile(cloth_color,(len(uv),1));edge=(uv.min(1)<.015)|(uv.max(1)>.985)
            cloth_color[edge]=[240.,191.,104.]
        add(np.asarray(self.x[step]),self.f,cloth_color,0)
        colors=np.tile([222.,216.,195.],(len(self.rest),1))
        if self.scene=='spin':
            # Material stripe follows obstacle vertex IDs, revealing actual surface rotation.
            stripe=np.abs(np.arctan2(self.rest[:,1],self.rest[:,0]))<.28;colors[stripe]=[67.,88.,93.]
        else:colors[:]=[159.,174.,182.]
        add(np.asarray(self.ox[step]),self.bf,colors,1)
        x=np.concatenate(xs);f=np.concatenate(fs);uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768;shadow=depth_map(uv,f)
        floorz=-.22 if self.scene=='spin' else 0.
        if self.params.get('drag_distance',0):floorz=-1.2
        add(np.array([[-80,-80,floorz],[80,-80,floorz],[80,80,floorz],[-80,80,floorz]]),np.array([[0,1,2],[0,2,3]],np.int32),[232.,230.,219.],2)
        x=np.concatenate(xs);f=np.concatenate(fs);uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768
        az,el=np.deg2rad([self.camera.get('camera_azimuth_deg',-65),elevation if elevation is not None else (25 if self.scene=='spin' else 48)]);view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.array([-np.sin(az),np.cos(az),0.]);up=np.cross(view,right)
        center=[0,0,self.params.get('sphere_height',.52)-.07 if self.scene=='spin' else .18]
        span=max(1.48,self.params.get('cloth_size',.96)*1.48) if self.scene=='spin' else 1.22
        center=self.camera.get('camera_center',center)
        span=self.camera.get('camera_span',span)
        if size[0]<700:span*=1.5
        p=(x-center)@np.column_stack((right,up,view));p[:,0]=w*.5+p[:,0]*h/span;p[:,1]=h*.54-p[:,1]*h/span
        im=Image.fromarray(studio_raster(p,x,np.concatenate(ns),f,np.concatenate(cs),np.concatenate(ks),uv,shadow,view,w,h)).resize(size,Image.Resampling.LANCZOS)
        self.cache=(key,im);return im.copy()


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--film',action='store_true');p.add_argument('--preview',action='store_true');a=p.parse_args()
    m=json.loads((a.run/'run.json').read_text());out=a.run/'film';out.mkdir(exist_ok=True)
    checked=None if a.preview else audit(a.run,m);k=m['levels'][-1]['level'];count=m['levels'][-1]['completed_steps'];dt=m['parameters']['dt']
    s=Scene(a.run,k);title='旋 / SPIN CYCLE' if m['scene']=='spin' else '落 / INTO THE BASIN'
    sheet=Image.new('RGB',(1280,720),'#e9e9e1')
    for j,step in enumerate(np.linspace(0,count,6).astype(int)):
        im=s.render(step,426,330);d=ImageDraw.Draw(im);label(d,(12,12),f'L{k} · t = {step*dt:.2f}s',16);sheet.paste(im,((j%3)*426,45+(j//3)*330))
    label(ImageDraw.Draw(sheet),(18,10),title+(' · 完整轨迹' if m['completed'] else ' · 试跑预览'),22);sheet.save(out/'contact_sheet.jpg')
    if not a.film:return
    if not m['completed'] or not checked['passed'] or len(m['levels'])!=3:raise ValueError('Complete audited run required')
    scenes=[Scene(a.run,j) for j in range(3)];fps=30;duration=count*dt;timeline=[];gif=[];total=round((2+4*duration)*fps)
    with imageio.get_writer(out/f'{m["scene"]}_720p.mp4',fps=fps,codec='libx264',macro_block_size=2,ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for i in range(total):
            t=i/fps
            if t<1:step=0;phase='opening'
            elif t<1+2*duration:step=min(count,round((t-1)*.5/dt));phase='motion'
            elif t<1+4*duration:step=min(count,round((t-1-2*duration)*.5/dt));phase='comparison'
            else:step=count;phase='final_hold'
            if phase=='comparison':
                im=Image.new('RGB',(1280,720),'#e9e9e1')
                for j,scene in enumerate(scenes):im.paste(scene.render(step,426,550),(j*426,105))
                d=ImageDraw.Draw(im);label(d,(36,24),'同一物理时刻 / 三层同步',28)
                for j,scene in enumerate(scenes):label(d,(28+j*426,83),f'L{j} · {len(scene.x[0]):,} 顶点',18)
            else:
                im=scenes[-1].render(step,1280,720);d=ImageDraw.Draw(im);label(d,(36,26),title,30);label(d,(38,72),'PROGRESSIVE DYNAMICS · NATIVE C-IPC',16)
                if m['scene']=='spin':
                    pt=step*dt
                    speed=m['parameters'].get('spin_speed',4.)
                    action='自由披覆' if pt<.8 else '球面平滑加速' if pt<1.6 else f'球面匀速 {speed:g} rad/s' if pt<3.2 else '球面平滑减速' if pt<4 else f'球面半速 {speed/2:g} rad/s'
                    label(d,(38,105),action,20)
            label(d,(38,679),f't = {step*dt:.2f}s · '+('定格' if phase in ('opening','final_hold') else '0.5× 慢放'),17)
            label(d,(805,679),f'μ = {m["material"]["friction"]} · 无布角固定 · 原始网格',16)
            writer.append_data(np.asarray(im));timeline.append(dict(frame=i,step=step,section=phase))
            if phase=='motion' and i%6==0:gif.append(im.resize((768,432)))
            if i%120==0:print(f'Rendered {i}/{total}',flush=True)
    gif[0].save(out/f'{m["scene"]}.gif',save_all=True,append_images=gif[1:],duration=200,loop=0)
    (out/'render_manifest.json').write_text(json.dumps(dict(completed=True,frames=total,fps=fps,seconds=total/fps,physical_seconds=duration,
        geometry='Exact saved cloth and obstacle vertices; smooth shading only. Floor is visual only; sphere stripe follows material vertices.',
        run_sha256=hashlib.sha256((a.run/'run.json').read_bytes()).hexdigest(),video_sha256=hashlib.sha256((out/f'{m["scene"]}_720p.mp4').read_bytes()).hexdigest(),timeline=timeline),indent=2))


if __name__=='__main__':main()
