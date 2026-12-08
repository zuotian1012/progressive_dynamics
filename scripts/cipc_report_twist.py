"""Inspect and render saved twisting states without geometry smoothing."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
from cipc_run_twist import target,angle
from progressive.prolongation import frames
from render_shirt_cinematic import normals
from cipc_studio_raster import studio_raster


def audit(run,m):
    if m.get('segments'):
        result=json.loads((run/'audit.json').read_text())
        for name,key in [('L0/positions.npy','positions_sha256'),('times.npy','times_sha256')]:
            if hashlib.sha256((run/name).read_bytes()).hexdigest()!=result[key]:raise ValueError('Assembled trajectory changed')
        for segment in result['segments']:
            root=Path(segment['path'])
            for name,key in [('run.json','run_sha256'),('audit.json','audit_sha256'),('L0/positions.npy','positions_sha256')]:
                if hashlib.sha256((root/name).read_bytes()).hexdigest()!=segment[key]:raise ValueError('Audited source segment changed')
        if not result['passed']:raise ValueError('Assembled trajectory did not pass')
        print(json.dumps(result,indent=2),flush=True)
        return result
    import ipctk
    ipctk.set_num_threads(2)
    mesh=np.load(run/'assets/mesh_0.npz');rest=mesh['vertices'];f=mesh['faces'].astype(np.int32);pins=mesh['pins']
    r=m['levels'][0];x=np.load(run/'L0/positions.npy',mmap_mode='r')[:r['completed_steps']+1]
    edges=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
    cm=ipctk.CollisionMesh(rest,edges,f);inv=frames(rest,f)[2]
    bad=[];stretch=[];errors=[];areas=[]
    for i,pos in enumerate(x):
        if not np.isfinite(pos).all():raise ValueError('Nonfinite state')
        if ipctk.has_intersections(cm,pos):bad.append(i)
        tri=pos[f];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
        stretch.append(float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max()))
        areas.append(float(np.linalg.norm(np.cross(ds[:,:,0],ds[:,:,1]),axis=1).min()/2))
        errors.append(float(np.max(np.abs(pos[pins]-target(rest,m['parameters'].get('time_offset',0)+i*m['parameters']['dt'])[pins]))))
    counters=np.loadtxt(run/'L0/raw/counter.txt',ndmin=2)[:r['completed_steps']]
    residual=np.loadtxt(run/'L0/raw/residual.txt',ndmin=2);cursor=0
    for j,row in enumerate(r['steps']):
        n=row['residual_log_rows'];group=residual[cursor:cursor+n];cursor+=n
        if len(group)<3 or not np.allclose(group[-3:,-1],row['last_three_residuals'],rtol=0,atol=0):
            raise ValueError(f'Actual residual log mismatch at step {j+1}')
        if int(counters[j,0])!=row['newton_iterations']:raise ValueError('Newton counter mismatch')
    seconds=np.array([v['seconds'] for v in r['steps']]);iterations=[v['newton_iterations'] for v in r['steps']]
    result=dict(completed=m['completed'],saved_states=len(x),intersecting_frames=bad,
        max_principal_stretch=max(stretch),max_boundary_error_m=max(errors),min_triangle_area_m2=min(areas),
        maximum_contacts=int(counters[:,1].max()),maximum_newton=max(iterations),
        all_actual_residual_histories_pass=all(v['three_actual_residuals_below_tolerance'] for v in r['steps']),
        proxy_evaluations=r['proxy_evaluations'],total_wall_seconds=m['last_invocation_seconds'],
        step_seconds_p50=float(np.percentile(seconds,50)),step_seconds_p95=float(np.percentile(seconds,95)),
        passed=m['completed'] and all(v['three_actual_residuals_below_tolerance'] for v in r['steps']) and not bad and max(stretch)<m['material']['strain_limit'] and max(errors)<m['parameters'].get('boundary_tolerance',1e-5) and min(areas)>1e-14,
        scope='All saved states checked for static self intersection; not independent continuous CCD certification. Only L0 simulated.',
        positions_sha256=hashlib.sha256((run/'L0/positions.npy').read_bytes()).hexdigest())
    (run/'audit.json').write_text(json.dumps(result,indent=2))
    np.savez(run/'metrics.npz',stretch=stretch,boundary_error=errors,min_area=areas,counters=counters)
    print(json.dumps(result,indent=2),flush=True)
    return result


def text(d,xy,s,size=22,color='#233e45'):
    d.text(xy,s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=color)


def render(run,m,film=False):
    level=m.get('level',0)
    mesh=np.load(run/f'assets/mesh_{level}.npz');rest=mesh['vertices'];f=mesh['faces'].astype(np.int32);pins=mesh['pins']
    positions=run/f'L{level}/positions.npy'
    x=np.load(positions,mmap_mode='r');count=m['levels'][0]['completed_steps'];dt=m['parameters']['dt']
    level_label=['最粗层','中层 · VelPro','细层 · VelPro'][level]
    length,width=np.ptp(rest,axis=0)[:2]
    time_offset=m['parameters'].get('time_offset',0)
    times=np.load(run/'times.npy') if (run/'times.npy').exists() else time_offset+np.arange(count+1)*dt
    if len(times)!=count+1 or np.any(np.diff(times)<=0):raise ValueError('Invalid saved-state timeline')
    dt_label=m['parameters'].get('dt_label') or f'{dt:g}'
    def nearest(t):
        j=min(count,int(np.searchsorted(times,t)))
        return j-1 if j and abs(times[j-1]-t)<abs(times[j]-t) else j
    tolerance=m['parameters']['tolerance']
    boundary_label='精确夹持' if m.get('moving_dbc') in ('feasible_exact_endpoint_then_constrained_newton','ccd_rank_checked_exact_loading_then_fixed_newton') else '运动夹持'
    with np.load(run/'assets/mesh_2.npz') as finest:proxy_vertices=len(finest['vertices'])
    out=run/'film';out.mkdir(exist_ok=True)
    colors=np.tile([44.,143.,145.],(len(rest),1))
    colors[rest[:,1]>.025]=[71,161,168];colors[rest[:,1]<-.025]=[31,111,133]
    colors[np.abs(rest[:,1])<.013]=[222,194,114];colors[pins]=[82,89,100]
    view=np.array([.16,-.78,.605]);view/=np.linalg.norm(view)
    right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
    basis=np.column_stack((right,up,view))
    vertical_extent=float(np.max(np.abs(np.asarray(x[:count+1])@up)))
    def frame(step,w=1280,h=720):
        world=np.asarray(x[step]);p=world@basis
        scale=min(w/1.25,(h*.5-155)/max(vertical_extent,1e-6))
        p[:,0]=w*.5+p[:,0]*scale;p[:,1]=h*.53-p[:,1]*scale
        im=Image.fromarray(studio_raster(p,world,normals(world,f),f,colors,np.zeros(len(f),np.int32),np.zeros_like(world),np.full((1,1),-1e10),view,w,h,twist_material_xy=rest[:,:2]))
        d=ImageDraw.Draw(im);t=float(times[step])
        phase='收拢' if t<1 else '扭转' if t<5 else '保持' if t<7 else '解扭' if t<11 else '末态保持'
        text(d,(38,26),'布料扭转 / TWISTING',30)
        if not m['completed']:
            text(d,(790,32),f'未完成 · {time_offset+count*dt:.2f} / {time_offset+m["parameters"]["steps"]*dt:.2f} s',21,color='#a54736')
        text(d,(40,74),f'{m.get("backend_label","C-IPC")} · PD {level_label} · {len(rest):,} 顶点 / {len(f):,} 三角形 · {boundary_label}',18)
        text(d,(40,105),f'{length:.1f} × {width:.2f} m · 零重力 · 零摩擦 · dt = {dt_label} s · Newton tol = {tolerance:g}',17)
        text(d,(40,h-98),f'{phase}   t = {t:.2f} s   相对角度 = {np.rad2deg(angle(t)):.0f}°',22)
        text(d,(40,h-61),m.get('strain_label','灰色条带为实际运动约束区域；金色中线用于观察扭转。'),17)
        proxy_label=f'{proxy_vertices:,} 顶点弹性代理' if level<2 else '最细层原网格弹性'
        text(d,(40,h-34),f'真实保存网格 · 仅平滑着色，无几何平滑 · {proxy_label}',15)
        return im
    samples=sorted(set(nearest(t) for t in [times[0],1,3,5,times[-1]]))
    for step in samples:frame(step).save(out/f'frame_{step:04}.png')
    chosen=[nearest(t) for t in [1,3,5,times[-1]]]
    sheet=Image.new('RGB',(1280,720))
    for j,step in enumerate(chosen):sheet.paste(frame(step).resize((640,360)),((j%2)*640,(j//2)*360))
    sheet.save(out/'contact_sheet.png')
    if film:
        fps=24;gif=[];timeline=[]
        with imageio.get_writer(out/f'twist_L{level}.mp4',fps=fps,codec='libx264',macro_block_size=2,ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
            for i in range(round((times[-1]-times[0])*fps)+1):
                step=nearest(times[0]+i/fps);im=frame(step);writer.append_data(np.asarray(im));timeline.append(step)
                if i%2==0:gif.append(im.resize((768,432)))
        gif[0].save(out/f'twist_L{level}.gif',save_all=True,append_images=gif[1:],duration=83,loop=0)
        (out/'render_manifest.json').write_text(json.dumps(dict(level=level,fps=fps,steps=timeline,times=[float(times[i]) for i in timeline],geometry=f'Exact saved L{level} positions; smooth normals only',positions_sha256=hashlib.sha256(positions.read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--film',action='store_true');p.add_argument('--preview',action='store_true');a=p.parse_args()
    m=json.loads((a.run/'run.json').read_text())
    if not a.preview:audit(a.run,m)
    render(a.run,m,a.film)
