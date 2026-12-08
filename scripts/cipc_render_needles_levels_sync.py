"""Render all three verified needle trajectories with one camera and exact time alignment."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from cipc_report_paper_demos import Scene,label


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--view',choices=['oblique','overhead'],default='oblique')
    p.add_argument('--camera-reference',type=Path,help='Reuse an existing render manifest camera and timeline exactly')
    p.add_argument('--output',type=Path,help='Separate render directory; preserves existing videos')
    a=p.parse_args()
    overhead=a.view=='overhead';elevation=90 if overhead else 22;azimuth=-90 if overhead else -65
    run=a.run.resolve();m=json.loads((run/'run.json').read_text());audit=json.loads((run/'audit.json').read_text())
    assert m['completed'] and audit['passed'] and len(m['levels'])==3
    count=m['parameters']['steps'];dt=m['parameters']['dt'];assert dt==.01
    for r in m['levels']:
        assert r['completed'] and r['completed_steps']==count
        for name in ('positions','obstacle_positions'):
            assert sha(run/f'L{r["level"]}/{name}.npy')==r[name+'_sha256']
    scenes=[Scene(run,k) for k in range(3)]
    az,el=np.deg2rad([azimuth,elevation]);view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    right=np.array([-np.sin(az),np.cos(az),0.]);up=np.cross(view,right)
    basis=np.column_stack((right,up,view));bounds=[]
    for scene in scenes:
        lo=np.full(3,np.inf);hi=-lo.copy()
        for x in scene.x:
            assert np.isfinite(x).all();projected=x@basis
            lo=np.minimum(lo,projected.min(0));hi=np.maximum(hi,projected.max(0))
        ob=scene.rest@basis;lo=np.minimum(lo,ob.min(0));hi=np.maximum(hi,ob.max(0));bounds.append((lo,hi))
    lo=np.min([b[0] for b in bounds],axis=0);hi=np.max([b[1] for b in bounds],axis=0)
    center=((lo+hi)/2)@basis.T
    panel_width,panel_height=640,800
    span=max((hi[1]-lo[1])/.82,(hi[0]-lo[0])/(panel_width/panel_height*.86))
    # Scene adds a 1.5 multiplier for narrow panels; compensate so this is
    # exactly the common spatial scale computed above.
    camera=dict(camera_center=center.tolist(),camera_span=float(span/1.5),camera_azimuth_deg=azimuth)
    reference=None;projected_bounds=[]
    if a.camera_reference:
        reference=json.loads(a.camera_reference.read_text())
        assert reference['completed'] and reference['size']==[1920,1080]
        assert reference['physical_seconds']==count*dt and reference['fps']==50
        assert reference['elevation_degrees']==elevation
        camera=dict(reference['camera'])
        # The original oblique manifest predates the explicit azimuth field.
        # Its renderer used Scene's documented -65 degree default.
        azimuth=camera.get('camera_azimuth_deg',-65)
        az,el=np.deg2rad([azimuth,elevation])
        view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.array([-np.sin(az),np.cos(az),0.]);up=np.cross(view,right)
        basis=np.column_stack((right,up,view));scale=panel_height/(camera['camera_span']*1.5)
        for k,scene in enumerate(scenes):
            lo=np.full(2,np.inf);hi=-lo.copy()
            for x in list(scene.x)+[scene.rest]:
                projected=(x-np.asarray(camera['camera_center']))@basis
                pixels=np.column_stack((panel_width*.5+projected[:,0]*scale,panel_height*.54-projected[:,1]*scale))
                lo=np.minimum(lo,pixels.min(0));hi=np.maximum(hi,pixels.max(0))
            if (lo<0).any() or (hi>[panel_width,panel_height]).any():
                raise ValueError(f'Reference camera clips L{k}: {lo}, {hi}; do not silently change framing')
            projected_bounds.append(dict(level=k,minimum_pixel=lo.tolist(),maximum_pixel=hi.tolist()))
    for scene in scenes:scene.camera=camera.copy()
    out=a.output.resolve() if a.output else run/('three_levels_sync_overhead' if overhead else 'three_levels_sync')
    out.mkdir(parents=True,exist_ok=True)
    fps=50;timeline=[];gif=[];movie=out/'needles_three_levels_1080p.mp4'
    samples={0:None,180:None,240:None,280:None,310:None,count:None}
    with imageio.get_writer(movie,fps=fps,codec='libx264',macro_block_size=2,
        ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for step in range(count+1):
            frame=Image.new('RGB',(1920,1080),'#e9eceb')
            for k,scene in enumerate(scenes):frame.paste(scene.render(step,panel_width,panel_height,elevation=elevation),(640*k,184))
            draw=ImageDraw.Draw(frame)
            backend_label='GPU · ' if m.get('backend')=='libuipc native CUDA PD' else ''
            label(draw,(34,22),backend_label+'针阵落布与两角拖动 · 三层同步'+('俯拍对比' if overhead else '对比'),36)
            label(draw,(36,76),'相同物理时刻 · 统一相机与比例 · 针径 2 mm · 针尖半径 0.2 mm · Newton tol = 1e-3',23)
            for k,scene in enumerate(scenes):
                label(draw,(30+640*k,126),f'L{k} · {len(scene.x[0]):,} 顶点',30)
                label(draw,(30+640*k,165),'PD 粗层轨迹' if k==0 else f'VelPro · 由 L{k-1} 驱动',19)
            start=m['parameters']['drag_start'];end=start+m['parameters']['drag_duration']
            phase='自由落布' if step*dt<=start else '两前角沿 +X 拖动 30 cm' if step*dt<end else '两前角保持位置'
            label(draw,(36,1024),f't = {step*dt:.2f} / {count*dt:.2f} s · 0.5× 慢放',25)
            label(draw,(1120,1024),phase,25)
            if overhead:label(draw,(1670,1024),'+X →',25)
            repeat=50 if step==0 else 51 if step==count else 1
            for _ in range(repeat):writer.append_data(np.asarray(frame));timeline.append(step)
            if step%5==0:gif.append(frame.resize((960,540),Image.Resampling.LANCZOS))
            if step in samples:samples[step]=frame.copy()
            if step%50==0:print(f'Rendered {step}/{count}',flush=True)
    durations=[100]*len(gif);durations[0]=durations[-1]=1000
    gif[0].save(out/'needles_three_levels.gif',save_all=True,append_images=gif[1:],duration=durations,loop=0)
    # Six overview frames, preserving the 16:9 ratio.
    sheet=Image.new('RGB',(1920,720))
    for j,frame in enumerate(samples.values()):sheet.paste(frame.resize((640,360)),((j%3)*640,(j//3)*360))
    sheet.save(out/'contact_sheet.jpg');samples[count].save(out/'final_frame.png')
    reader=imageio.get_reader(movie);metadata=reader.get_meta_data();decoded=0
    for frame in reader:
        assert frame.shape==(1080,1920,3);decoded+=1
    reader.close();assert decoded==len(timeline) and metadata['fps']==fps
    if reference:assert timeline==reference['timeline']
    manifest=dict(completed=True,frames=decoded,fps=fps,size=[1920,1080],seconds=decoded/fps,
        physical_seconds=count*dt,columns=['L0','L1','L2'],camera=camera,elevation_degrees=elevation,
        all_columns_use_same_step=True,all_columns_use_same_camera=True,timeline=timeline,
        geometry='Exact saved states; no temporal interpolation or geometric subdivision. Shading only; floor is visual.',
        run_sha256=sha(run/'run.json'),audit_sha256=sha(run/'audit.json'),video_sha256=sha(movie))
    if reference:
        manifest.update(camera_reference=str(a.camera_reference.resolve()),camera_reference_sha256=sha(a.camera_reference),
                        effective_azimuth_degrees=azimuth,reference_camera_unchanged=True,projected_geometry_bounds=projected_bounds)
    (out/'render_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Verified {decoded} frames: {movie}',flush=True)


if __name__=='__main__':main()
