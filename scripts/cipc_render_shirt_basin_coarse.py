"""Audit and render a completed coarse track while later levels keep running."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['NUMBA_NUM_THREADS']='2'
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import ipctk
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from cipc_report_paper_demos import Scene,label
from progressive.prolongation import frames


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
    run=a.run.resolve();out=run/'coarse_film';out.mkdir(exist_ok=True)
    m=json.loads((run/'run.json').read_text());r=m['levels'][0]
    assert r['level']==0 and r['completed'] and r['completed_steps']==m['parameters']['steps']
    for name in ('positions','obstacle_positions'):
        assert sha(run/f'L0/{name}.npy')==r[name+'_sha256']
    (out/'source_snapshot.json').write_text(json.dumps(dict(material=m['material'],parameters=m['parameters'],level=r),indent=2))
    scene=Scene(run,0);x=scene.x;ox=scene.ox;f=scene.f;rest=scene.material_rest
    scene_meta=json.loads((run/'assets/scene.json').read_text())
    title=f'衣服侧立 {scene_meta["tilt_degrees"]:g}° 落盆' if scene_meta.get('tilt_degrees') else '衣服落盆'
    count=r['completed_steps'];dt=m['parameters']['dt'];duration=count*dt
    seconds=np.array([s['seconds'] for s in r['steps']]);iterations=np.array([s['newton_iterations'] for s in r['steps']])
    speed=np.linalg.norm(np.diff(x,axis=0)/dt,axis=2)
    summary=dict(level='L1 (internal index 0)',vertices=len(rest),faces=len(f),steps=count,dt_s=dt,physical_duration_s=duration,
        solver_seconds=float(seconds.sum()),mean_step_seconds=float(seconds.mean()),median_step_seconds=float(np.median(seconds)),
        p95_step_seconds=float(np.percentile(seconds,95)),max_step_seconds=float(seconds.max()),slowest_step=int(seconds.argmax()+1),
        simulated_steps_per_wall_second=float(count/seconds.sum()),wall_seconds_per_simulated_second=float(seconds.sum()/duration),
        real_time_factor=float(duration/seconds.sum()),mean_newton_iterations=float(iterations.mean()),
        maximum_newton_iterations=int(iterations.max()),preview_steps=[s['step'] for s in r['steps'] if s['preview_stop']],
        native_accepted_steps=r['native_converged_steps'],native_residual_history_exceptions=[s['step'] for s in r['steps'] if not s['preview_stop'] and not s['three_actual_residuals_below_tolerance']],
        final_mean_vertex_speed_m_s=float(speed[-1].mean()),final_rms_vertex_speed_m_s=float(np.sqrt(np.mean(speed[-1]**2))),
        final_max_vertex_speed_m_s=float(speed[-1].max()),peak_mean_vertex_speed_m_s=float(speed.mean(1).max()),
        final_fraction_inside=float(((np.linalg.norm(x[-1,:,:2],axis=1)<.44)&(x[-1,:,2]<.33)).mean()),
        speed_scope='Vertex displacement over the last dt; unweighted vertex statistics. Solver time excludes initialization and rendering; not an isolated performance benchmark.')
    ipctk.set_num_threads(1)
    faces=np.vstack([f,scene.bf+len(rest)]).astype(np.int32)
    edges=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0).astype(np.int32)
    cm=ipctk.CollisionMesh(np.vstack([rest,scene.rest]),edges,faces);inv=frames(rest,f)[2]
    bad=[];stretch=0.
    for i,pos in enumerate(x):
        world=np.vstack([pos,ox[i]]);assert np.isfinite(world).all()
        if ipctk.has_intersections(cm,world):bad.append(i)
        tri=pos[f];ds=np.stack([tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]],axis=2)
        stretch=max(stretch,float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max()))
    counters=np.loadtxt(run/'L0/raw/counter.txt',ndmin=2);residual=np.loadtxt(run/'L0/raw/residual.txt',ndmin=2);cursor=0
    assert len(counters)==count
    for i,s in enumerate(r['steps']):
        n=int(counters[i,0]);group=residual[cursor:cursor+n];cursor+=n
        assert n==s['newton_iterations'] and np.array_equal(group[-3:,-1],s['last_three_residuals'])
    assert cursor==len(residual)
    summary['audit']=dict(saved_states=len(x),static_intersection_steps=bad,maximum_principal_stretch=stretch,
        native_logs_match=True,trajectory_hash_verified=True,passed=not bad and stretch<m['material']['strain_limit'],
        scope='Static intersections at saved frames; not independent continuous CCD certification.')
    (out/'coarse_metrics.json').write_text(json.dumps(summary,indent=2))
    assert summary['audit']['passed']
    print(json.dumps(summary,indent=2),flush=True)
    fps=30;w,h=1280,720;total=round((2+4*duration)*fps);timeline=[]
    movie=out/'shirt_basin_L1_mu03_720p.mp4'
    with imageio.get_writer(movie,fps=fps,codec='libx264',macro_block_size=2,
            ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for i in range(total):
            t=i/fps
            if t<1:step,phase,el=0,'opening',48
            elif t<1+2*duration:step,phase,el=min(count,round((t-1)*.5/dt)),'oblique',48
            elif t<1+4*duration:step,phase,el=min(count,round((t-1-2*duration)*.5/dt)),'overhead',78
            else:step,phase,el=count,'final_hold',78
            im=scene.render(step,w,h,elevation=el);d=ImageDraw.Draw(im)
            label(d,(34,22),title+f' · L1 粗层 · μ = {m["material"]["friction"]:g}',30)
            label(d,(36,68),'8,638 顶点 / 17,000 三角形 · 原生 C-IPC CPU',18)
            label(d,(36,104),'斜视 · 下落与盆沿接触' if el==48 else '俯视 · 衣服折叠形态',19)
            label(d,(36,676),f't = {step*dt:.2f} s · '+('定格' if phase in ('opening','final_hold') else '0.5× 慢放'),20)
            label(d,(714,676),f'粗层预览 · 含 {len(summary["preview_steps"])} 次无下降退出',18)
            writer.append_data(np.asarray(im));timeline.append(dict(frame=i,step=step,section=phase,elevation=el))
            if i==0:im.save(out/'opening.png')
            if i%120==0:print(f'Rendered {i}/{total}',flush=True)
    manifest=dict(frames=total,fps=fps,width=w,height=h,seconds=total/fps,physical_duration_s=duration,
        geometry='Exact saved vertices; smooth shading only; no spatial or temporal interpolation. Floor is visual only.',
        positions_sha256=r['positions_sha256'],obstacle_positions_sha256=r['obstacle_positions_sha256'],
        video_sha256=sha(movie),timeline=timeline)
    (out/'render_manifest.json').write_text(json.dumps(manifest,indent=2))
    reader=imageio.get_reader(movie);meta=reader.get_meta_data();sheet=Image.new('RGB',(1920,720))
    samples=[0,48,75,165,270,405];decoded=0
    for i,frame in enumerate(reader):
        assert frame.shape==(h,w,3)
        if i in samples:
            j=samples.index(i);sheet.paste(Image.fromarray(frame).resize((640,360),Image.Resampling.LANCZOS),((j%3)*640,(j//3)*360))
        decoded+=1
    reader.close();assert decoded==total and meta['fps']==fps
    sheet.save(out/'decoded_contact_sheet.jpg')
    (out/'media_check.json').write_text(json.dumps(dict(passed=True,decoded_frames=decoded,fps=fps,width=w,height=h,seconds=decoded/fps,video_sha256=sha(movie)),indent=2))
    print('Video complete and decoded',flush=True)


if __name__=='__main__':main()
