"""Audit and visualize only accepted states of the C-IPC shirt run."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from progressive.prolongation import frames
from scripts.report_bunny_ground_fine import rasterize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--accepted-prefix',action='store_true')
    a=p.parse_args();root=a.run;meta=json.loads((root/'run.json').read_text())
    diagnostic_mode=json.loads((root/'diagnostic_mode.json').read_text()) if (root/'diagnostic_mode.json').exists() else None
    if not meta['completed'] and not a.accepted_prefix:raise ValueError('Require --accepted-prefix for unfinished runs')
    count=meta['completed_steps']
    if count<1:raise ValueError('No accepted steps')
    out=root/('report' if meta['completed'] else 'report_prefix');out.mkdir(exist_ok=True)
    x=np.load(root/'positions.npy',mmap_mode='r')[:count+1]
    b=np.load(root/'boundary.npy',mmap_mode='r')[:count+1]
    f=np.load(root/'faces.npy');bf=np.load(root/'boundary_faces.npy')
    level=meta.get('level',1)
    mesh=np.load(a.assets/f'mesh_{level}.npz');_,_,inv,_=frames(mesh['vertices'],mesh['faces'])
    steps=[json.loads(s) for s in (root/'steps.jsonl').read_text().splitlines()][:count]
    counters=np.loadtxt(root/'raw/counter.txt',ndmin=2)[:count]
    native_stretch=np.loadtxt(root/'raw/stretch.txt',ndmin=2)[:count,0]
    if len(steps)!=count or len(counters)!=count:raise ValueError('Missing accepted-step logs')
    stretch=[]
    import ipctk
    ipctk.set_num_threads(1)
    all_faces=np.vstack((f,bf+len(x[0])))
    edges=np.unique(np.sort(np.vstack((all_faces[:,[0,1]],all_faces[:,[1,2]],all_faces[:,[2,0]])),axis=1),axis=0)
    collision=ipctk.CollisionMesh(np.vstack((x[0],b[0])),edges.astype(np.int32),all_faces.astype(np.int32))
    cloth_count=len(x[0]);collision.can_collide=lambda i,j:i<cloth_count or j<cloth_count
    intersections=[]
    for step,(points,boundary) in enumerate(zip(x,b)):
        if not np.isfinite(points).all() or not np.isfinite(boundary).all():raise ValueError('Nonfinite accepted state')
        tri=points[f];ds=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)
        stretch.append(float(np.linalg.svd(ds@inv,compute_uv=False)[:,0].max()))
        if ipctk.has_intersections(collision,np.vstack((points,boundary))):intersections.append(step)
    preview_steps=[s for s in steps if s.get('preview_stop',False)]
    for s in steps:
        if s.get('preview_stop',False):
            info=s.get('preview_info',{})
            if (s['converged'] or not info.get('stopped') or meta.get('preview_gamma',0)<=0
                    or not 0<=info['alpha']<info['gamma']<info['feasible_alpha']
                    or not info['restored_pre_search_position']):raise ValueError('Invalid preview acceptance')
        elif not s['converged']:raise ValueError('Native step did not complete')
    drop=meta.get('scene')=='freefall_ground'
    actual=[v for s in steps for v in s['last_three_residuals'] if v is not None]
    contact=np.flatnonzero(counters[:,1]>0)+1
    audit=dict(completed=meta['completed'],status=meta['status'],backend=meta['backend'],accepted_steps=count,requested_steps=meta['steps'],
        diagnostic_mode=diagnostic_mode,
        strictly_converged_steps=count-len(preview_steps),preview_stopped_steps=[s['step'] for s in preview_steps],
        maximum_preview_direction_rms=max((s['preview_info']['direction_rms'] for s in preview_steps),default=None),
        physical_time=count*meta['dt'],first_contact_step=int(contact[0]) if len(contact) else None,
        maximum_contacts=int(counters[:,1].max()),maximum_stretch=max(stretch),maximum_native_stretch=float(native_stretch.max()),
        maximum_boundary_error=max(s['boundary_target_error'] for s in steps),
        maximum_newton_iterations=max(s['newton_iterations'] for s in steps),
        maximum_logged_tail_residual=max(actual) if actual else None,
        residual_history_role='Diagnostic only; does not override native stopping',
        steps_without_three_actual_residuals_below_tolerance=[s['step'] for s in steps
            if not s.get('three_actual_residuals_below_tolerance',all(v is not None and v<=meta['parameters']['tolerance'] for v in s['last_three_residuals']))],
        static_cloth_intersection_frames=intersections,geometry_checks_passed=not intersections and max(stretch)<1.1,
        final_height_range=[float(x[-1,:,2].min()),float(x[-1,:,2].max())],
        stage='freefall and ground contact' if drop else ('settling' if count<=60 else 'robot motion'),
        scope='Accepted finite states, native convergence/contact logs, recomputed strain, checked moving boundary targets, independent static cloth intersections (rigid-rigid excluded); no independent continuous CCD certification')
    if drop:
        precontact=int(contact[0])-1 if len(contact) else count
        t=np.arange(precontact+1)
        expected=x[0,None].repeat(len(t),axis=0).copy()
        expected[:,:,2]-=(.5*9.81*meta['dt']**2*t*(t+1))[:,None]
        velocity=(x[-1]-x[-2])/meta['dt']
        audit.update(freefall_precontact_steps=precontact,
            freefall_max_position_error_m=float(np.abs(x[:len(t)]-expected).max()),
            freefall_error_role='Diagnostic position difference, not an additional step acceptance criterion',
            minimum_ground_gap_m=float(x[:,:,2].min()),
            final_rms_speed_m_s=float(np.sqrt(np.mean(np.sum(velocity**2,axis=1)))),
            final_max_speed_m_s=float(np.linalg.norm(velocity,axis=1).max()),
            robot_objects=len(meta['input_manifest']['objects']),cloth_pins=0)
        audit['geometry_checks_passed'] &= audit['minimum_ground_gap_m']>0
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    light=np.array([-.3,-.5,1.]);light/=np.linalg.norm(light)
    floor_tiles=[];tile_colors=[]
    if drop:
        # Display-only checker pattern on the same z=0 floor; cloth is unmodified.
        for i in range(-10,10):
            for j in range(-10,10):
                q=np.array([[i,j,0],[i+1,j,0],[i+1,j+1,0],[i,j+1,0]],dtype=float)*.15
                q[:,2]=1e-7
                floor_tiles.extend([q[[0,1,2]],q[[0,2,3]]])
                tile_colors.extend([[.72,.74,.72] if (i+j)%2 else [.82,.84,.82]]*2)
    def render(step):
        im=Image.new('RGB',(1280,720),'#eef0f2');draw=ImageDraw.Draw(im)
        label='衣服自由落体落地' if drop else '叠衣服'
        boundary_label='固定地面 · 无夹爪 · 无衣服固定点' if drop else '原生移动夹爪边界'
        backend_label=('C-IPC 最细层' if meta.get('elastic_mapping')=='identity' else
            'C-IPC Direct 对照' if meta.get('elastic_model')=='direct' else 'C-IPC + PSQ')
        if diagnostic_mode and diagnostic_mode['mode']=='exact-gradient':backend_label='C-IPC 完整梯度诊断对照'
        if meta.get('method')=='velpro':backend_label+=' + VelPro'
        draw.text((22,15),f'{backend_label} · {label} L{level} · {len(x[0]):,} 顶点',font=font,fill='#1b3448')
        draw.text((22,48),f'时间步 {step}/{meta["steps"]} · 物理时间 {step*meta["dt"]:.3f} s · {boundary_label}',font=small,fill='#465768')
        for panel,view in enumerate([np.array([.8,-1.5,1.15]),np.array([0.,-.001,1.])]):
            view/=np.linalg.norm(view);right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
            basis=np.column_stack((right,up,view));center=(np.array([0,0,.12]) if drop else np.array([.667,0,.86]))@basis
            tri=np.vstack((x[step][f],b[step][bf]));n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)
            base=np.vstack((np.tile([.25,.6,.76],(len(f),1)),np.tile([.76,.77,.73],(12,1)),np.tile([.33,.37,.42],(len(bf)-12,1))))
            colors=base*(.55+.45*np.abs(n@light))[:,None]
            if drop:
                tri=np.vstack((tri,np.asarray(floor_tiles)))
                colors=np.vstack((colors,np.asarray(tile_colors)))
            rgba=rasterize(tri@basis,colors,center[:2]-[.65,.65],center[:2]+[.65,.65],620,620)
            pic=Image.fromarray(rgba).transpose(Image.Transpose.FLIP_TOP_BOTTOM);im.paste(pic,(panel*640+10,80),pic)
        ending='单步诊断对照，非完整落地验证' if diagnostic_mode else ('完整运行' if meta['completed'] else '未完成，仅显示已接受前缀')
        if preview_steps:ending+=f' · 粗层预览早停 {len(preview_steps)} 步'
        draw.text((22,698),'实际接受网格 · 无几何平滑 · '+ending,font=small,fill='#465768')
        return im
    render(count).save(out/'latest.png')
    selected=np.unique(np.linspace(0,count,min(count+1,25)).astype(int));images=[render(s) for s in selected]
    durations=[max(50,int((selected[min(i+1,len(selected)-1)]-s)*meta['dt']*5000)) for i,s in enumerate(selected)];durations[-1]=800
    images[0].save(out/'trajectory.gif',save_all=True,append_images=images[1:],duration=durations,loop=0)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
