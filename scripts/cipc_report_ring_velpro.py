"""Audit three ring levels and render their synchronized trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import imageio.v2 as imageio
from cipc_report_ring import Scene,audit,label
from cipc_pd import load_hierarchy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--film',action='store_true')
    p.add_argument('--preview',action='store_true');p.add_argument('--ccd',action='store_true')
    a=p.parse_args();m=json.loads((a.run/'run.json').read_text())
    scenes=[Scene(a.run,k) for k in range(len(m['levels']))]
    count=min(s.count for s in scenes);dt=m['parameters']['dt']
    lo=min(s.view_middle-s.view_span/2 for s in scenes)
    hi=max(s.view_middle+s.view_span/2 for s in scenes)
    for s in scenes:s.view_middle=(lo+hi)/2;s.view_span=hi-lo;s.playback_speed=.25
    out=a.run/'film';out.mkdir(exist_ok=True)

    def comparison(step):
        im=Image.new('RGB',(1280,720),'#edf0ee')
        label(im,(28,18),'圆环穿布 / L0 → L1 → L2 · VelPro',28)
        label(im,(30,60),'同一物理时刻 · 相同视角比例 · 无几何插值',17)
        for k,s in enumerate(scenes):
            im.paste(s.render(step,426,555),(k*426,110))
            label(im,(25+k*426,92),f'L{k} · {len(s.rest):,} 顶点'+(' · 父轨迹' if k==0 else ' · VelPro'),17)
        label(im,(30,680),f't = {step*dt:.2f} s · 0.25× 慢放 · 孔径 5 cm · 初始间隙 5 cm · g = 0 · μ = 0',17)
        return im

    comparison(count).save(out/'comparison_latest.png')
    sheet=Image.new('RGB',(1280,800),'#edf0ee')
    for j,step in enumerate(np.linspace(0,count,6).astype(int)):
        im=scenes[-1].render(step,426,370);label(im,(14,10),f'L{scenes[-1].level} · t = {step*dt:.2f} s',18)
        sheet.paste(im,((j%3)*426,55+(j//3)*370))
    label(sheet,(22,12),'圆环穿布 · VelPro · 最细已计算层',24);sheet.save(out/'contact_sheet.jpg')
    if a.preview:return
    checks=[audit(s,a.ccd) for s in scenes]
    h=load_hierarchy(a.run/'assets',3);continuation=[]
    for k in range(1,len(scenes)):
        r=m['levels'][k]
        parent_file=a.run/f'L{k-1}/positions.npy'
        parent_hash_ok=hashlib.sha256(parent_file.read_bytes()).hexdigest()==r['parent_positions_sha256']
        initial_error=float(np.max(np.abs(h.adjacent[k-1].position(scenes[k-1].x[0])-scenes[k].x[0])))
        prediction_error=max(q['prediction_check_max_abs'] for q in r['steps'])
        continuation.append(dict(level=k,parent_hash_ok=parent_hash_ok,initial_max_abs_error=initial_error,
            maximum_prediction_error=prediction_error,
            passed=parent_hash_ok and initial_error<1e-12 and prediction_error<1e-12))
    summary=dict(completed=m['completed'],levels=checks,continuation=continuation,
        saved_states_and_continuation_passed=all(q['saved_state_passed'] for q in checks) and all(q['passed'] for q in continuation),
        all_continuous_checks_passed=bool(a.ccd and all(q['passed'] for q in checks)),
        scope='Identical geometry/material/driver, imported L0 and adjacent VelPro L1/L2. Straight-frame CCD flags remain separate from saved-state checks.')
    (a.run/'audit_all.json').write_text(json.dumps(summary,indent=2))
    if not a.film:return
    if not m['completed'] or len(scenes)!=3 or not summary['saved_states_and_continuation_passed']:
        raise ValueError('Completed three-level run with saved-state and continuation checks required')
    duration=count*dt;fps=30;speed=.25;segment=duration/speed;total=round((2+2*segment)*fps)
    video=out/'ring_velpro_L012_720p.mp4';gif=[];timeline=[]
    with imageio.get_writer(video,fps=fps,codec='libx264',macro_block_size=2,
        ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-movflags','+faststart']) as writer:
        for i in range(total):
            t=i/fps
            if t<1:step=0;section='fine';im=scenes[-1].composite(step)
            elif t<1+segment:
                step=min(count,round((t-1)*speed/dt));section='fine';im=scenes[-1].composite(step)
            elif t<1+2*segment:
                step=min(count,round((t-1-segment)*speed/dt));section='comparison';im=comparison(step)
            else:step=count;section='comparison';im=comparison(step)
            writer.append_data(np.asarray(im));timeline.append(dict(step=step,section=section))
            if section=='comparison' and i%3==0:gif.append(im.resize((960,540)))
            if i%90==0:print(f'Render {i}/{total}',flush=True)
    gif[0].save(out/'ring_velpro_L012.gif',save_all=True,append_images=gif[1:],duration=100,loop=0)
    reader=imageio.get_reader(video);decoded=sum(1 for _ in reader);reader.close()
    if decoded!=total:raise ValueError('Video decode count mismatch')
    (out/'render_manifest.json').write_text(json.dumps(dict(frames=total,decoded_frames=decoded,fps=fps,
        physical_seconds=duration,playback_speed=speed,source_frames=timeline,
        geometry='Exact saved vertices; smooth shading only; synchronized physical time and matched side-view scale.',
        full_continuous_audit_passed=summary['all_continuous_checks_passed'],
        video_sha256=hashlib.sha256(video.read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':main()
