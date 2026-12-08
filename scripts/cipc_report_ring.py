"""Audit and render the requested L0-only cloth-through-ring preview."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import ipctk
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
from cipc_run_ring import target
from progressive.prolongation import frames
from render_shirt_cinematic import normals, depth_map, LB
from cipc_studio_raster import studio_raster


def label(im, xy, text, size=22):
    ImageDraw.Draw(im).text(xy,text,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill='#233e45')


class Scene:
    def __init__(self, run, level=0):
        self.run=run;self.meta=json.loads((run/'run.json').read_text())
        self.level=level
        self.playback_speed=.5
        mesh=np.load(run/f'assets/mesh_{level}.npz');ob=np.load(run/'assets/obstacle.npz')
        self.rest=mesh['vertices'];self.cf=mesh['faces'].astype(np.int32);self.pins=mesh['pins']
        self.bv=ob['vertices'];self.bf=ob['faces'].astype(np.int32)
        self.count=self.meta['levels'][level]['completed_steps']
        self.x=np.load(run/f'L{level}/positions.npy',mmap_mode='r')[:self.count+1]
        self.ox=np.load(run/f'L{level}/obstacle_positions.npy',mmap_mode='r')[:self.count+1]
        self.f=np.vstack((self.cf,self.bf+len(self.rest))).astype(np.int32)
        col=np.tile([43.,137.,126.],(len(self.rest),1))
        col[np.max(np.abs(self.rest[:,:2]),axis=1)>.29]=[234.,182.,91.]
        col[self.pins]=[175.,72.,55.]
        self.colors=np.vstack((col,np.tile([148.,162.,177.],(len(self.bv),1))))
        self.kind=np.r_[np.zeros(len(self.cf),np.int32),np.ones(len(self.bf),np.int32)]
        az,el=np.deg2rad([-65,16])
        view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        heights=np.r_[np.asarray(self.x).reshape(-1,3)@up,self.bv@up]
        self.view_middle=float((heights.min()+heights.max())/2)
        self.view_span=max(1.03,float(np.ptp(heights))*1.18)

    def render(self,step,w,h,top=False):
        size=(w,h);w=int(w*1.25);h=int(h*1.25)
        x=np.vstack((self.x[step],self.ox[step]))
        norm=np.vstack((normals(np.asarray(self.x[step]),self.cf),normals(np.asarray(self.ox[step]),self.bf)))
        az,el=np.deg2rad([-65,88 if top else 16])
        view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        span=max(.28,6*self.meta['parameters']['radius']) if top else self.view_span
        p=x@np.column_stack((right,up,view))
        if not top:p[:,1]-=self.view_middle
        p[:,0]=w*.5+p[:,0]*h/span;p[:,1]=h*.5-p[:,1]*h/span
        uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768
        shadow=np.full((768,768),-1e10)
        return Image.fromarray(studio_raster(p,x,norm,self.f,self.colors,self.kind,uv,shadow,view,w,h)).resize(size,Image.Resampling.LANCZOS)

    def composite(self,step):
        im=Image.new('RGB',(1280,720),'#edf0ee')
        im.paste(self.render(step,850,600),(0,95))
        im.paste(self.render(step,420,420,True),(850,135))
        label(im,(32,20),'布料穿环 / FRICTIONLESS RING PULL',29)
        method='VelPro' if self.meta['levels'][self.level].get('method')=='velpro' else 'PD'
        label(im,(34,65),f'{method} · C-IPC CPU · L{self.level} / {len(self.rest)} 顶点 · μ = 0 · 孔径 {200*self.meta["parameters"]["radius"]:g} cm · g = {self.meta["material"]["gravity"]:g} m/s²',18)
        label(im,(890,112),'环口俯视 / CLOSE-UP',17)
        label(im,(875,570),'红色：中央运动约束点' if len(self.pins)==1 else '红色：运动约束夹持区',17)
        label(im,(875,602),'黄色：布料外边缘',17)
        if 'initial_gap' in self.meta['parameters']:
            label(im,(875,634),f'初始间隙 {100*self.meta["parameters"]["initial_gap"]:g} cm',17)
        t=step*self.meta['parameters']['dt']
        label(im,(34,680),f't = {t:.2f} s · '+('平滑下拉' if t<self.meta['parameters']['pull_duration'] else '保持夹持')+f' · {self.playback_speed:g}× 慢放',18)
        return im


def audit(s, continuous=False):
    ipctk.set_num_threads(2)
    m=s.meta;r=m['levels'][s.level];dt=m['parameters']['dt'];out=s.run;k=s.level
    if r['completed']:
        for name in ('positions','obstacle_positions'):
            if hashlib.sha256((out/f'L{k}/{name}.npy').read_bytes()).hexdigest()!=r[name+'_sha256']:
                raise ValueError('Trajectory digest mismatch')
    edges=np.unique(np.sort(s.f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
    cm=ipctk.CollisionMesh(np.vstack((s.rest,s.bv)),edges,s.f)
    inv=frames(s.rest,s.cf)[2]
    intersections=[];ccd_limited=[];stretch=0.;err=0.;ring_error=0.;previous=None
    crossed_hole=set();crossed_outside=set();metrics=[]
    for i,pos in enumerate(s.x):
        world=np.vstack((pos,s.ox[i]))
        if not np.isfinite(world).all():raise ValueError('Nonfinite state')
        if ipctk.has_intersections(cm,world):intersections.append(i)
        tri=pos[s.cf];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
        step_stretch=float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max());stretch=max(stretch,step_stretch)
        wanted=target(s.rest,i*dt,m['parameters']['pull_duration'],m['parameters'].get('travel',.85))
        err=max(err,float(np.max(np.abs(pos[s.pins]-wanted[s.pins]))))
        ring_error=max(ring_error,float(np.max(np.abs(s.ox[i]-s.bv))))
        if previous is not None:
            if continuous:
                alpha=float(ipctk.compute_collision_free_stepsize(cm,previous,world))
                if alpha<1.:ccd_limited.append(dict(step=i,collision_free_fraction=alpha))
            old=previous[:len(pos)];ids=np.flatnonzero((old[:,2]>0)&(pos[:,2]<=0))
            if len(ids):
                u=old[ids,2]/(old[ids,2]-pos[ids,2]);hit=old[ids]+u[:,None]*(pos[ids]-old[ids])
                for j,radius in zip(ids,np.linalg.norm(hit[:,:2],axis=1)):
                    (crossed_hole if radius<m['parameters']['radius'] else crossed_outside).add(int(j))
        previous=world
        metrics.append(dict(step=i,time=i*dt,maximum_stretch=step_stretch,
            vertices_below_ring=int(np.sum(pos[:,2]<-.016)),vertices_ever_crossed_hole=len(crossed_hole),
            vertices_ever_crossed_outside=len(crossed_outside)))
        if i%100==0:print(f'Audit {i}/{s.count}',flush=True)
    counters=np.loadtxt(out/f'L{k}/raw/counter.txt',ndmin=2)[:s.count]
    residual=np.loadtxt(out/f'L{k}/raw/residual.txt',ndmin=2);cursor=0
    for i,row in enumerate(r['steps']):
        n=int(counters[i,0]);group=residual[cursor:cursor+n];cursor+=n
        if n!=row['newton_iterations'] or not np.allclose(group[-3:,-1],row['last_three_residuals'],atol=0,rtol=0):
            raise ValueError('Native residual/counter mismatch')
    saved_state_passed=bool(not intersections and stretch<m['material']['strain_limit'] and err<1e-4 and ring_error<1e-8)
    result=dict(passed=bool(saved_state_passed and not ccd_limited),saved_state_passed=saved_state_passed,
        level=k,completed=r['completed'],run_completed=m['completed'],frames=len(s.x),intersecting_frames=intersections,
        continuous_linear_frame_paths_checked=continuous,ccd_limited_steps=ccd_limited,
        maximum_stretch=stretch,maximum_grip_error=err,maximum_ring_error=ring_error,
        all_last_three_residuals_below_tolerance=all(q['three_actual_residuals_below_tolerance'] for q in r['steps']),
        all_final_residuals_below_tolerance=all(q['final_actual_residual']<m['parameters']['tolerance'] for q in r['steps']),
        steps_with_fewer_than_three_residuals=[q['step'] for q in r['steps'] if len(q['last_three_residuals'])<3],
        maximum_newton=int(counters[:,0].max()) if len(counters) else 0,
        maximum_contacts=int(counters[:,1].max()) if len(counters) else 0,
        solve_seconds=sum(q['seconds'] for q in r['steps']),
        final_height_range=[float(s.x[-1,:,2].min()),float(s.x[-1,:,2].max())],
        final_vertices_below_ring=metrics[-1]['vertices_below_ring'],
        vertices_ever_crossed_hole=len(crossed_hole),vertices_ever_crossed_outside=len(crossed_outside),
        scope='Saved-state intersection and principal-stretch checks. Optional CCD checks straight paths between saved frames at zero separation; conservative fractions below one flag uncertified straight interpolation, not necessarily intersection along the native Newton path. No finite-thickness certificate. Vertex crossings are diagnostics, not material-area flux.')
    suffix='' if len(m['levels'])==1 else f'_L{k}'
    (out/f'audit{suffix}.json').write_text(json.dumps(result,indent=2))
    (out/f'metrics{suffix}.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--level',type=int,default=0)
    p.add_argument('--film',action='store_true');p.add_argument('--preview',action='store_true');p.add_argument('--ccd',action='store_true')
    p.add_argument('--playback-speed',type=float,default=.5)
    a=p.parse_args();s=Scene(a.run,a.level);out=a.run/('film' if len(s.meta['levels'])==1 else f'film_L{a.level}');out.mkdir(exist_ok=True)
    if a.playback_speed<=0:p.error('Playback speed must be positive')
    s.playback_speed=a.playback_speed
    checked=None if a.preview else audit(s,a.ccd)
    sheet=Image.new('RGB',(1280,800),'#edf0ee')
    for j,step in enumerate(np.linspace(0,s.count,6).astype(int)):
        im=s.render(step,426,370);label(im,(14,10),f't = {step*s.meta["parameters"]["dt"]:.2f} s',18)
        sheet.paste(im,((j%3)*426,55+(j//3)*370))
    label(sheet,(22,12),f'布料穿环 · L{a.level} · 零摩擦 · 原始仿真几何',24)
    sheet.save(out/'contact_sheet.jpg')
    if not a.film:return
    if not s.meta['levels'][a.level]['completed'] or checked is None or not checked['saved_state_passed']:raise ValueError('Complete saved-state-audited level required')
    fps=30;dt=s.meta['parameters']['dt'];duration=s.count*dt;total=round((2+duration/a.playback_speed)*fps)
    gif=[];timeline=[]
    video=out/f'ring_mu0_L{a.level}_720p.mp4'
    with imageio.get_writer(video,fps=fps,codec='libx264',macro_block_size=2,
        ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for i in range(total):
            step=min(s.count,max(0,round((i/fps-1)*a.playback_speed/dt)))
            im=s.composite(step);writer.append_data(np.asarray(im));timeline.append(step)
            if i%3==0:gif.append(im.resize((768,432)))
            if i%90==0:print(f'Render {i}/{total}',flush=True)
    gif[0].save(out/f'ring_mu0_L{a.level}.gif',save_all=True,append_images=gif[1:],duration=100,loop=0)
    reader=imageio.get_reader(video);decoded=sum(1 for _ in reader);reader.close()
    if decoded!=total:raise ValueError('Video frame count mismatch')
    (out/'render_manifest.json').write_text(json.dumps(dict(frames=total,decoded_frames=decoded,fps=fps,
        physical_seconds=duration,playback_speed=a.playback_speed,
        geometry='Exact saved simulation vertices, no geometric smoothing/interpolation. Smooth shading only. No decorative gripper or floor.',
        saved_state_audit_passed=checked['saved_state_passed'],full_audit_passed=checked['passed'],
        straight_frame_interpolation_flagged_steps=len(checked['ccd_limited_steps']),
        source_frames=timeline,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':main()
