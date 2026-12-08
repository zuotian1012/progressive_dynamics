"""Independent saved-state audit and exact-geometry film for vertical plate L0."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import ipctk
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
from progressive.prolongation import frames
from render_shirt_cinematic import normals, LB
from cipc_studio_raster import studio_raster


def label(im,xy,text,size=22):
    ImageDraw.Draw(im).text(xy,text,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill='#233e45')


class Scene:
    def __init__(self,run,level=0):
        self.run=run;self.meta=json.loads((run/'run.json').read_text())
        self.level=level
        self.record=next(r for r in self.meta['levels'] if r['level']==level)
        self.count=self.record['completed_steps']
        c=np.load(run/f'assets/mesh_{level}.npz');b=np.load(run/'assets/obstacle.npz')
        self.rest=c['vertices'];self.cf=c['faces'].astype(np.int32)
        self.bv=b['vertices'];self.bf=b['faces'].astype(np.int32)
        self.x=np.load(run/f'L{level}/positions.npy',mmap_mode='r')[:self.count+1]
        self.ox=np.load(run/f'L{level}/obstacle_positions.npy',mmap_mode='r')[:self.count+1]
        self.f=np.vstack((self.cf,self.bf+len(self.rest))).astype(np.int32)
        col=np.tile([43.,137.,126.],(len(self.rest),1))
        u=self.rest[:,0]+.5
        v=self.rest[:,1]+.5 if self.meta['scene']=='horizontal_cloth_vertical_plate' else self.rest[:,2]-.1
        col[(u<.02)|(u>.98)|(v<.02)|(v>.98)]=[234.,182.,91.]
        self.colors=np.vstack((col,np.tile([148.,162.,177.],(len(self.bv),1))))
        self.kind=np.r_[np.zeros(len(self.cf),np.int32),np.ones(len(self.bf),np.int32)]

    def render(self,step,w=1280,h=720,az=-48):
        x=np.vstack((self.x[step],self.ox[step]))
        norm=np.vstack((normals(np.asarray(self.x[step]),self.cf),normals(self.bv,self.bf)))
        ground=self.meta['scene']=='vertical_cloth_ground'
        az,el=np.deg2rad([az,28 if ground else 15])
        view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        no_contact=self.meta['material'].get('no_contact',False)
        span=3.7 if no_contact else 2.7
        center=[0,0,-.35] if no_contact else [0,0,.05]
        if ground:span=3.5;center=[0,0,.35]
        p=(x-center)@np.column_stack((right,up,view))
        p[:,0]=w*.5+p[:,0]*h/span;p[:,1]=h*.53-p[:,1]*h/span
        uv=x@LB;uv[:,:2]=(uv[:,:2]/3+.5)*768
        im=Image.fromarray(studio_raster(p,x,norm,self.f,self.colors,self.kind,uv,np.full((768,768),-1e10),view,w,h))
        return im


def audit(s,ccd):
    ipctk.set_num_threads(2)
    m=s.meta;r=s.record;root=s.run/f'L{s.level}';n=len(s.rest)
    if r['completed']:
        for name in ('positions','obstacle_positions'):
            assert hashlib.sha256((root/f'{name}.npy').read_bytes()).hexdigest()==r[name+'_sha256']
    for name,digest in m['assets_sha256'].items():
        assert hashlib.sha256((s.run/'assets'/name).read_bytes()).hexdigest()==digest
    snap=hashlib.sha256((s.run/'runner_snapshot.py').read_bytes()).hexdigest()
    assert snap==next(v for k,v in m['sources_sha256'].items() if k.endswith(m.get('runner_file','cipc_run_vertical_plate.py')))
    edges=np.unique(np.sort(s.f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
    cm=ipctk.CollisionMesh(np.vstack((s.rest,s.bv)),edges,s.f)
    inv=frames(s.rest,s.cf)[2];bad=[];limited=[];metrics=[];previous=None;stretch=0.;error=0.
    for i,pos in enumerate(s.x):
        world=np.vstack((pos,s.ox[i]));assert np.isfinite(world).all()
        if ipctk.has_intersections(cm,world):bad.append(i)
        tri=pos[s.cf];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
        sigma=float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max());stretch=max(stretch,sigma)
        error=max(error,float(np.max(np.abs(s.ox[i]-s.bv))))
        if ccd and previous is not None:
            alpha=float(ipctk.compute_collision_free_stepsize(cm,previous,world))
            if alpha<1:limited.append(dict(step=i,alpha=alpha))
        previous=world
        metrics.append(dict(step=i,time=i*m['parameters']['dt'],maximum_stretch=sigma,
            centroid=pos.mean(0).tolist(),minimum_z=float(pos[:,2].min()),maximum_z=float(pos[:,2].max())))
        if i%50==0:print(f'Audit {i}/{s.count}',flush=True)
    counters=np.loadtxt(root/'raw/counter.txt',ndmin=2)[:s.count]
    if counters.shape[1]==1:
        assert m['material'].get('no_contact',False),'Missing contact counters in a contact-enabled run'
        contact_counts=np.zeros(s.count,dtype=int)
    else:
        contact_counts=counters[:,1]
    residual=np.loadtxt(root/'raw/residual.txt',ndmin=2);cursor=0
    for i,row in enumerate(r['steps']):
        nn=int(counters[i,0]);group=residual[cursor:cursor+nn];cursor+=nn
        assert nn==row['newton_iterations']
        assert np.allclose(group[-3:,-1],row['last_three_residuals'],atol=0,rtol=0)
    contact=np.flatnonzero(contact_counts>0)
    report=dict(level=s.level,completed=r['completed'],frames=len(s.x),intersecting_frames=bad,maximum_stretch=stretch,
        maximum_obstacle_error=error,maximum_newton=int(counters[:,0].max()),maximum_contacts=int(contact_counts.max()),
        contact_counts_recorded=counters.shape[1]>1,
        first_contact_time=float((contact[0]+1)*m['parameters']['dt']) if len(contact) else None,
        all_last_three_residuals_below_tolerance=all(q['three_actual_residuals_below_tolerance'] for q in r['steps']),
        residual_outlier_steps=[q['step'] for q in r['steps'] if not q['three_actual_residuals_below_tolerance']],
        preview_stopped_steps=sum(q['preview_stop'] for q in r['steps']),
        proxy_hessian_calls=r['proxy_evaluations'][2],solve_seconds=sum(q['seconds'] for q in r['steps']),
        final_height_range=[metrics[-1]['minimum_z'],metrics[-1]['maximum_z']],
        saved_state_passed=bool((not bad or m['material'].get('no_contact',False)) and stretch<m['material']['strain_limit'] and error<1e-12),
        intersections_permitted=bool(m['material'].get('no_contact',False)),
        continuous_linear_frame_paths_checked=ccd,ccd_limited_steps=limited,
        scope='Saved-state intersections, principal stretch, fixed plate and native log consistency. Optional zero-separation CCD of straight saved-frame interpolation is not finite-thickness or native Newton-path certification.')
    if s.level>0:
        from cipc_pd import load_hierarchy
        h=load_hierarchy(s.run/'assets',3);lower=np.load(s.run/f'L{s.level-1}/positions.npy',mmap_mode='r')
        assert hashlib.sha256((s.run/f'L{s.level-1}/positions.npy').read_bytes()).hexdigest()==r['parent_positions_sha256']
        np.testing.assert_allclose(h.adjacent[s.level-1].position(h.rests[s.level-1]),s.rest,rtol=0,atol=1e-12)
        report['maximum_prediction_check_error']=max(q['prediction_check_max_abs'] for q in r['steps'])
        report['all_prediction_position_checks_passed']=all(q['current_position_unchanged_by_prediction'] for q in r['steps'])
        area=frames(s.rest,s.cf)[3];mass=np.zeros(n);np.add.at(mass,s.cf.ravel(),np.repeat(area/3,3));mass/=mass.sum()
        differences=[]
        for i,pos in enumerate(s.x):
            delta=pos-h.adjacent[s.level-1].position(lower[i])
            differences.append(float(np.sqrt(np.sum(mass*np.sum(delta*delta,axis=1)))))
        report['parent_position_difference_mass_rms_m']=dict(maximum=max(differences),final=differences[-1])
    suffix='' if s.level==0 else f'_L{s.level}'
    (s.run/f'audit{suffix}.json').write_text(json.dumps(report,indent=2))
    (s.run/f'metrics{suffix}.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path)
    p.add_argument('--level',type=int,default=0)
    p.add_argument('--preview',action='store_true');p.add_argument('--film',action='store_true');p.add_argument('--ccd',action='store_true')
    a=p.parse_args();s=Scene(a.run,a.level);out=a.run/('film' if a.level==0 else f'film_L{a.level}');out.mkdir(exist_ok=True)
    report=None if a.preview else audit(s,a.ccd)
    sheet=Image.new('RGB',(1280,800),'#edf0ee')
    for j,step in enumerate(np.linspace(0,s.count,6).astype(int)):
        im=s.render(step,426,370);label(im,(12,10),f't = {step*s.meta["parameters"]["dt"]:.2f} s',18)
        sheet.paste(im,((j%3)*426,55+(j//3)*370))
    label(sheet,(20,12),f'竖直方布撞竖板 · L{a.level} / {len(s.rest):,} 顶点 · 实际仿真几何',24)
    sheet.save(out/'contact_sheet.jpg')
    for step in (0,s.count):s.render(step).save(out/f'frame_{step:04d}.png')
    if not a.film:return
    assert s.meta['completed'] and report['saved_state_passed']
    fps=30;dt=s.meta['parameters']['dt'];duration=s.count*dt;total=round((2+duration/.5)*fps)
    gif=[];timeline=[];video=out/f'vertical_plate_L{a.level}_720p.mp4'
    with imageio.get_writer(video,fps=fps,codec='libx264',macro_block_size=2,
        ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for i in range(total):
            step=min(s.count,max(0,round((i/fps-1)*.5/dt)))
            im=s.render(step)
            label(im,(30,20),'竖直方布撞竖板 / VERTICAL PLATE IMPACT',28)
            method='PD' if a.level==0 else 'VelPro'
            label(im,(32,61),f'C-IPC · {method} L{a.level} · {len(s.rest):,} 顶点 · L2 弹性代理 16,641 顶点',18)
            label(im,(32,673),f't = {step*dt:.2f} s · 0.5× 慢放 · μ = 0.3',18)
            label(im,(780,673),'布与板均 1 × 1 m · 无布料固定点',18)
            writer.append_data(np.asarray(im));timeline.append(step)
            if i%3==0:gif.append(im.resize((768,432)))
            if i%90==0:print(f'Render {i}/{total}',flush=True)
    gif[0].save(out/f'vertical_plate_L{a.level}.gif',save_all=True,append_images=gif[1:],duration=100,loop=0)
    reader=imageio.get_reader(video);decoded=sum(1 for _ in reader);reader.close();assert decoded==total
    (out/'render_manifest.json').write_text(json.dumps(dict(frames=total,decoded_frames=decoded,fps=fps,
        physical_seconds=duration,playback_speed=.5,source_frames=timeline,
        geometry='Exact saved simulation vertices; no geometry or time interpolation, smooth shading only; no floor',
        video_sha256=hashlib.sha256(video.read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':main()
