"""Compare completed L1/L2/L3 shirt trajectories on one physical timeline."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.linalg import splu
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from progressive.prolongation import ShellProlongation
from progressive.metrics import consistency_metrics
from scripts.report_bunny_ground_fine import rasterize


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=ROOT/'output/shirt_four_level_corrected_20261130/assets')
    a=p.parse_args();out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True)
    roots={k:ROOT/'output'/name for k,name in enumerate([
        'cipc_shirt_drop_preview_L1_20261201','cipc_shirt_drop_velpro_L2_20261201',
        'cipc_shirt_drop_velpro_L3_20261201'],1)}
    metas={k:json.loads((r/'run.json').read_text()) for k,r in roots.items()}
    x={k:np.load(r/'positions.npy',mmap_mode='r') for k,r in roots.items()}
    meshes={k:np.load(a.assets/f'mesh_{k}.npz') for k in roots}
    faces={k:m['faces'] for k,m in meshes.items()}
    boundaries={k:np.load(r/'boundary.npy',mmap_mode='r') for k,r in roots.items()}
    bf=np.load(roots[1]/'boundary_faces.npy')
    steps=metas[1]['steps'];dt=metas[1]['dt'];times=np.arange(steps+1)*dt
    provenance={}
    for k,m in metas.items():
        if not m['completed'] or m['completed_steps']!=steps or m['dt']!=dt or m['level']!=k:
            raise ValueError('Require completed synchronized levels')
        if x[k].shape!=(steps+1,len(meshes[k]['vertices']),3) or not np.isfinite(x[k]).all():
            raise ValueError('Invalid trajectory')
        if not np.array_equal(faces[k],np.load(roots[k]/'faces.npy')):raise ValueError('Topology mismatch')
        if not np.array_equal(boundaries[k],boundaries[1]):raise ValueError('Boundary trajectory mismatch')
        if k>1:
            for name,digest in m['parent']['files_sha256'].items():
                if sha(roots[k-1]/name)!=digest:raise ValueError('Parent provenance mismatch')
        provenance[f'L{k}']={name:sha(roots[k]/name) for name in ('run.json','positions.npy','faces.npy')}
    masses={}
    for k,m in meshes.items():
        tri=m['vertices'][faces[k]]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
        mass=np.zeros(len(m['vertices']))
        np.add.at(mass,faces[k].ravel(),np.repeat(area*200*.0002/3,3))
        if np.any(mass<=0):raise ValueError('Nonpositive mass')
        masses[k]=mass
    U12=load_npz(a.assets/'map_1_2.npz');U23=load_npz(a.assets/'map_2_3.npz')
    pairs=[(1,2,U12),(2,3,U23),(1,3,U23@U12)]
    metrics={};series={};final_errors={};transfers={};solve_errors=[];reference_errors=[]
    for c,f,U in pairs:
        name=f'L{f}_to_L{c}'
        P=ShellProlongation(meshes[c]['vertices'],meshes[f]['vertices'],faces[c],U,
                           np.load(a.assets/f'anchors_{c}_{f}.npy'))
        transfers[name]=P
        A=(U.T@U).tocsc();factor=splu(A)
        data={key:[] for key in ('raw_eq13_kg_m2','paper_rms_mm','paper_max_mm','centroid_shift_mm',
                               'prolongation_rms_mm','prolongation_p95_mm','prolongation_max_mm')}
        for s in range(steps+1):
            rhs=U.T@x[f][s];restricted=factor.solve(rhs)
            solve_errors.append(float(np.linalg.norm(A@restricted-rhs)/max(np.linalg.norm(rhs),1e-30)))
            delta=restricted-x[c][s]
            d=float(np.sum(masses[c][:,None]*delta**2))
            distances=np.linalg.norm(x[f][s]-P.position(x[c][s]),axis=1)
            data['raw_eq13_kg_m2'].append(d)
            data['paper_rms_mm'].append(1000*np.sqrt(d/masses[c].sum()))
            data['paper_max_mm'].append(float(1000*np.linalg.norm(delta,axis=1).max()))
            data['centroid_shift_mm'].append(float(1000*np.linalg.norm(np.sum(masses[c][:,None]*delta,axis=0)/masses[c].sum())))
            data['prolongation_rms_mm'].append(float(1000*np.sqrt(np.mean(distances**2))))
            data['prolongation_p95_mm'].append(float(1000*np.percentile(distances,95)))
            data['prolongation_max_mm'].append(float(1000*distances.max()))
            if s in (0,17,72):
                reference=consistency_metrics(x[c][s],x[f][s],P,masses[c],masses[f])
                reference_errors.append(abs(reference['coarse_rms_m']*1000-data['paper_rms_mm'][-1]))
            if s==steps:final_errors[name]=1000*distances
        data={key:np.array(value) for key,value in data.items()};series[name]=data
        curve=data['paper_rms_mm'];peak=int(curve.argmax())
        metrics[name]=dict(initial_paper_rms_mm=float(curve[0]),mean_paper_rms_mm=float(curve[1:].mean()),
            peak_paper_rms_mm=float(curve[peak]),peak_step=peak,peak_time_s=float(times[peak]),
            final_paper_rms_mm=float(curve[-1]),final_paper_max_mm=float(data['paper_max_mm'][-1]),
            final_centroid_shift_mm=float(data['centroid_shift_mm'][-1]),
            final_prolongation_rms_mm=float(data['prolongation_rms_mm'][-1]),
            final_prolongation_p95_mm=float(data['prolongation_p95_mm'][-1]),
            final_prolongation_max_mm=float(data['prolongation_max_mm'][-1]),
            precontact_max_paper_rms_mm=float(curve[:17].max()),coarse_mass_kg=float(masses[c].sum()))
        if f==c+1:
            prior=json.loads((roots[f]/'velpro_audit.json').read_text())
            if abs(metrics[name]['final_prolongation_rms_mm']-1000*prior['final_parent_prolongation_rms_distance_m'])>1e-9:
                raise ValueError('Previous forward-prolongation audit disagrees')
        print(name,json.dumps(metrics[name]),flush=True)
    if max(solve_errors)>1e-10 or max(reference_errors)>1e-9:raise ValueError('Projection cross-check failed')
    summary=dict(dt=dt,steps=steps,physical_time=steps*dt,metrics=metrics,
        formula='R=(U.T U)^-1 U.T; d=||R x_f-x_c||^2_Mc; normalized RMS=1000 sqrt(d/sum(m_c)) mm',
        reference='Local PD++ paper Section 7 Eq.13, tmp/pdfs/pdpp-readable.txt:1187-1205',
        mass='Native lumped rest-triangle mass: density 200 kg/m3 * thickness .0002 m * area / 3',
        mean_frames='1..72; frame zero retained in curves and initial baseline',
        convention='All vertices; world coordinates; no rigid alignment or initial-offset subtraction; L3 to L1 uses U23 U12 directly',
        forward_metric='Unweighted vertex RMS of x_f-P(x_c); includes nonlinear PSQ offsets and fine enrichment',
        scope='Geometric cross-level difference, not physical ground-truth error, convergence proof, or a paper-specified pass/fail threshold',
        consistency_weight=0,L1_preview_steps=[20,38,50,58],L2_L3_all_native_converged=True,
        max_projection_solve_relative_error=max(solve_errors),max_existing_metric_crosscheck_mm=max(reference_errors),
        sources_sha256=provenance,script_sha256=sha(Path(__file__)),
        assets_sha256={name:sha(a.assets/name) for name in ('mesh_1.npz','mesh_2.npz','mesh_3.npz',
            'map_1_2.npz','map_2_3.npz','anchors_1_2.npy','anchors_2_3.npy','anchors_1_3.npy')})
    (out/'comparison.json').write_text(json.dumps(summary,indent=2))
    (out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    np.savez_compressed(out/'curves.npz',time_s=times,**{f'{name}__{key}':v for name,data in series.items() for key,v in data.items()})
    fontpath='C:/Windows/Fonts/msyh.ttc'
    plt.rcParams['font.family']=FontProperties(fname=fontpath).get_name();plt.rcParams['axes.unicode_minus']=False
    colors=['#176b9c','#d16b30','#8453a5'];labels=['L2 → L1','L3 → L2','L3 → L1']
    fig,axs=plt.subplots(1,2,figsize=(13,4.6),dpi=160)
    for ax,key,title in zip(axs,['paper_rms_mm','prolongation_rms_mm'],
                           ['论文公式 (13)：细层投影回粗层','辅助指标：细层与粗层非线性延拓的位置差']):
        for (name,data),color,label in zip(series.items(),colors,labels):ax.plot(times,data[key],color=color,label=label,lw=2)
        ax.axvline(17*dt,color='#64748b',ls=':',lw=1,label='首次接触')
        ax.set(xlabel='物理时间（s）',ylabel='RMS（mm）',title=title,xlim=(0,.6),ylim=(0,None))
        ax.grid(alpha=.18);ax.legend(frameon=False)
    fig.suptitle('三层衣服落地：一致性随时间变化',fontsize=17)
    fig.tight_layout();fig.savefig(out/'consistency_curves.png');plt.close(fig)
    # One camera, scale, light and physical frame for all levels; no alignment/smoothing.
    font=ImageFont.truetype(fontpath,23);small=ImageFont.truetype(fontpath,17);heading=ImageFont.truetype(fontpath,27)
    light=np.array([-.3,-.5,1.]);light/=np.linalg.norm(light)
    tile_tri=[];tile_color=[]
    for i in range(-10,10):
        for j in range(-10,10):
            q=np.array([[i,j,0],[i+1,j,0],[i+1,j+1,0],[i,j+1,0]],float)*.15;q[:,2]=1e-7
            tile_tri.extend([q[[0,1,2]],q[[0,2,3]]]);tile_color.extend([[.72,.74,.72] if (i+j)%2 else [.82,.84,.82]]*2)
    tile_tri=np.array(tile_tri);tile_color=np.array(tile_color)
    views=[]
    for view in (np.array([.8,-1.5,1.15]),np.array([0.,-.001,1.])):
        view/=np.linalg.norm(view);right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right)
        views.append(np.column_stack((right,np.cross(view,right),view)))
    def panel(k,s,basis,error=None):
        tri=np.vstack((x[k][s][faces[k]],boundaries[k][s][bf]))
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)
        base=np.vstack((np.tile([.25,.6,.76],(len(faces[k]),1)),np.tile([.76,.77,.73],(len(bf),1))))
        if error is not None:base[:len(faces[k])]=plt.get_cmap('magma')(np.clip(error[faces[k]].mean(1)/40,0,1))[:,:3]
        color=base*(.55+.45*np.abs(n@light))[:,None] if error is None else base
        center=np.array([0,0,.12])@basis
        # Equal pixels per metre in both axes; a rectangular viewport must not stretch the cloth.
        half=np.array([.65,.65*430/470])
        rgba=rasterize(np.vstack((tri,tile_tri))@basis,np.vstack((color,tile_color)),
            center[:2]-half,center[:2]+half,470,430)
        return Image.fromarray(rgba).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    def render(s):
        im=Image.new('RGB',(1440,1060),'#eef0f2');draw=ImageDraw.Draw(im)
        draw.text((20,12),'C-IPC 三层：L1 基础轨迹 → VelPro L2 → VelPro L3',font=heading,fill='#1b3448')
        draw.text((20,51),f'第 {s:02d}/{steps} 步   ·   t = {times[s]:.3f} s   ·   同一相机、比例与物理时刻   ·   无时间插值',font=small,fill='#465768')
        for col,k in enumerate((1,2,3)):
            draw.text((col*480+20,89),f'L{k}   {len(x[k][0]):,} 顶点',font=font,fill='#1b3448')
            for row,basis in enumerate(views):
                pic=panel(k,s,basis);im.paste(pic,(col*480+5,126+row*444),pic)
        draw.text((20,1020),'上：斜视   下：俯视   ·   实际网格，无平滑   ·   L1 有 4 步预览早停；L2、L3 全部原生收敛',font=small,fill='#465768')
        return im
    selected=set(np.linspace(0,steps,25).astype(int));gif_frames=[];webp=[]
    for s in range(steps+1):
        im=render(s)
        if s in selected:gif_frames.append(im)
        buffer=io.BytesIO();im.save(buffer,format='WEBP',quality=88);webp.append(base64.b64encode(buffer.getvalue()).decode())
        if s in (0,17,30,72):im.save(out/f'frame_{s:03d}.png')
        if s%12==0:print(f'RENDERED {s}/{steps}',flush=True)
    gif_frames[0].save(out/'three_levels.gif',save_all=True,append_images=gif_frames[1:],duration=[120,130]*12+[1000],loop=0)
    heat=Image.new('RGB',(1440,530),'#eef0f2');draw=ImageDraw.Draw(heat)
    draw.text((20,10),'末帧局部差异：|x细 − P(x粗)|   ·   三幅图共用 0–40 mm 色标',font=font,fill='#1b3448')
    for col,((c,f,U),label) in enumerate(zip(pairs,['L2 − P12(L1)','L3 − P23(L2)','L3 − P13(L1)'])):
        draw.text((col*480+20,52),label,font=small,fill='#465768')
        pic=panel(f,steps,views[1],final_errors[f'L{f}_to_L{c}']);heat.paste(pic,(col*480+5,80),pic)
    heat.save(out/'local_difference_panels.png')
    # Attach an exact colorbar to the scientific heatmap.
    fig=plt.figure(figsize=(14.4,6.2),dpi=100);ax=fig.add_axes([0,.16,1,.84]);ax.imshow(heat);ax.axis('off')
    cax=fig.add_axes([.25,.09,.5,.025]);fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,40),cmap='magma'),cax=cax,orientation='horizontal',label='顶点差异的三角形均值（mm）；超过 40 mm 截断显示')
    fig.savefig(out/'local_difference.png');plt.close(fig)
    rows=''.join(f'<tr><td>{label}</td><td>{d["initial_paper_rms_mm"]:.3f}</td><td>{d["mean_paper_rms_mm"]:.3f}</td><td>{d["peak_paper_rms_mm"]:.3f}</td><td>{d["final_paper_rms_mm"]:.3f}</td></tr>' for label,d in zip(labels,metrics.values()))
    html='''<!doctype html><meta charset="utf-8"><title>三层衣服：同步动画与一致性</title>
<style>body{max-width:1440px;margin:20px auto;padding:0 16px;font:17px/1.6 system-ui;color:#1b3448;background:#eef0f2}img{width:100%;display:block}button,select{font:inherit;padding:6px 14px}input{width:65%;vertical-align:middle}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px 12px;text-align:right;border-bottom:1px solid #d4dde4}td:first-child,th:first-child{text-align:left}p{max-width:1100px}</style>
<h1>三层衣服：同步动画与层间一致性</h1><p>原始 73 个状态，同一时刻、比例与相机；可暂停并拖动逐帧对比。未重新仿真，未作位置对齐或几何平滑。</p>
<button id="play">暂停</button> <select id="rate"><option value=".2">0.2× 慢放</option><option value="1">1× 实时</option></select> <input id="slider" type="range" min="0" max="72" value="0" step="1"><span id="time"></span>
<img id="frame"><p id="metric"></p><h2>论文公式 (13)：投影回粗层后的质量加权 RMS</h2>
<p>R=(UᵀU)⁻¹Uᵀ；d=‖R x细 − x粗‖²_M粗；表中毫米 RMS=1000√(d/Σm粗)。L3→L1 使用 U23 U12 的一次最小二乘投影。保留初态投影偏差，不扣除基线，不作刚体对齐；均值取第1–72步。</p>
<table><tr><th>比较</th><th>初态 mm</th><th>时间平均 mm</th><th>峰值 mm</th><th>末帧 mm</th></tr>ROWS</table>
<img src="consistency_curves.png"><h2>局部差异</h2><img src="local_difference.png">
<p>局部图使用完整非线性延拓差 |x细−P(x粗)|，包含细节增量，与论文投影指标不同。差异不等于物理真解误差；论文未给本场景的一致性验收阈值。本次一致性权重为0，L1含4个预览早停；L2和L3全部原生收敛。</p>
<script>const frames=FRAMES,curves=CURVES;let n=0,running=true,last=performance.now();
const frame=document.querySelector('#frame'),slider=document.querySelector('#slider'),time=document.querySelector('#time'),metric=document.querySelector('#metric'),button=document.querySelector('#play');
function show(){frame.src='data:image/webp;base64,'+frames[n];slider.value=n;time.textContent=' '+n+'/72 · '+(n/120).toFixed(3)+' s';metric.textContent='当前论文指标 RMS：'+Object.entries(curves).map(([k,v])=>k.replaceAll('_',' ')+' '+v[n].toFixed(3)+' mm').join('  |  ')}
slider.oninput=()=>{n=+slider.value;running=false;button.textContent='播放';show()};button.onclick=()=>{running=!running;button.textContent=running?'暂停':'播放';last=performance.now()};document.querySelector('#rate').onchange=()=>last=performance.now();
function tick(now){if(running){if(now-last>2000)last=now;let interval=n===72?1000:1000/120/(+document.querySelector('#rate').value),moved=false;while(now-last>=interval){last+=interval;n=(n+1)%73;interval=n===72?1000:1000/120/(+document.querySelector('#rate').value);moved=true}if(moved)show()}requestAnimationFrame(tick)}show();requestAnimationFrame(tick);</script>'''
    html=html.replace('ROWS',rows).replace('FRAMES',json.dumps(webp)).replace('CURVES',json.dumps({k:v['paper_rms_mm'].tolist() for k,v in series.items()}))
    (out/'index.html').write_text(html,encoding='utf-8')
    print('COMPLETED',out,flush=True)


if __name__=='__main__':main()
