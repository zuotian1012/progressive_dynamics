"""CPU-only studio rendering of the completed historical L0--L3 trajectories.

Per-pixel depth, two-sided smooth lighting and soft table shadows. Vertex
positions/faces are never smoothed or interpolated; only camera motion is eased.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, hashlib, json, math, time, sys
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import imageio.v2 as imageio

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'output/shirt_four_levels_cinematic_20261126'
W,H,FPS=1920,1080,30
END=3476
LIGHT=np.array([-.45,-.55,1.]);LIGHT/=np.linalg.norm(LIGHT)
LR=np.cross([0.,0.,1.],LIGHT);LR/=np.linalg.norm(LR)
LU=np.cross(LIGHT,LR)
LB=np.column_stack((LR,LU,LIGHT))
CENTER=np.array([.66,0.,.84])
FONT='C:/Windows/Fonts/msyh.ttc'
NUMFONT='C:/Windows/Fonts/bahnschrift.ttf'

@njit(cache=True)
def normals(x,f):
    out=np.zeros_like(x)
    for t in f:
        a=x[t[1]]-x[t[0]]; b=x[t[2]]-x[t[0]]
        n=np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])
        for j in range(3):out[t[j]]+=n
    for i in range(len(x)):
        length=np.sqrt(np.sum(out[i]**2))
        if length>1e-20:out[i]/=length
    return out

@njit(cache=True)
def depth_map(p,f,size=768):
    depth=np.full((size,size),-1e10)
    for t in f:
        a=p[t[0]];b=p[t[1]];c=p[t[2]]
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-14:continue
        xmin=max(0,int(math.floor(min(a[0],b[0],c[0]))));xmax=min(size-1,int(math.ceil(max(a[0],b[0],c[0]))))
        ymin=max(0,int(math.floor(min(a[1],b[1],c[1]))));ymax=min(size-1,int(math.ceil(max(a[1],b[1],c[1]))))
        for y in range(ymin,ymax+1):
            for x in range(xmin,xmax+1):
                u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/den
                v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/den
                w=1-u-v
                if min(u,v,w)<-1e-8:continue
                z=u*a[2]+v*b[2]+w*c[2]
                if z>depth[y,x]:depth[y,x]=z
    return depth

@njit(cache=True)
def raster(p,world,norm,f,color,kind,shadow_uv,shadow,view,width,height):
    img=np.empty((height,width,3),np.uint8)
    zbuf=np.full((height,width),-1e10)
    for y in range(height):
        for x in range(width):
            vignette=1-.045*((x-width*.5)**2/(width*.5)**2+(y-height*.4)**2/(height*.8)**2)
            for k in range(3):img[y,x,k]=int((237 if k==0 else 239 if k==1 else 238)*vignette)
    light=np.array([-.36650833,-.44795462,.81446296])
    half=light+view;half/=np.sqrt(np.sum(half*half))
    ss=shadow.shape[0]
    for index in range(len(f)):
        t=f[index];a=p[t[0]];b=p[t[1]];c=p[t[2]]
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-14:continue
        xmin=max(0,int(math.floor(min(a[0],b[0],c[0]))));xmax=min(width-1,int(math.ceil(max(a[0],b[0],c[0]))))
        ymin=max(0,int(math.floor(min(a[1],b[1],c[1]))));ymax=min(height-1,int(math.ceil(max(a[1],b[1],c[1]))))
        typ=kind[index]
        for y in range(ymin,ymax+1):
            for x in range(xmin,xmax+1):
                u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/den
                v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/den
                w=1-u-v
                if min(u,v,w)<-1e-8:continue
                z=u*a[2]+v*b[2]+w*c[2]
                if z<=zbuf[y,x]:continue
                zbuf[y,x]=z
                nx=u*norm[t[0],0]+v*norm[t[1],0]+w*norm[t[2],0]
                ny=u*norm[t[0],1]+v*norm[t[1],1]+w*norm[t[2],1]
                nz=u*norm[t[0],2]+v*norm[t[1],2]+w*norm[t[2],2]
                length=math.sqrt(nx*nx+ny*ny+nz*nz)
                if length>1e-20:nx/=length;ny/=length;nz/=length
                nv=nx*view[0]+ny*view[1]+nz*view[2]
                if nv<0:nx=-nx;ny=-ny;nz=-nz;nv=-nv
                diffuse=max(0.,nx*light[0]+ny*light[1]+nz*light[2])
                ambient=.57+.1*max(0.,nz)
                spec=max(0.,nx*half[0]+ny*half[1]+nz*half[2])**(48 if typ==1 else 20)
                rim=(1-max(0.,nv))**3
                shade=ambient+.32*diffuse
                occlusion=0.
                if typ==2:
                    ux=u*shadow_uv[t[0],0]+v*shadow_uv[t[1],0]+w*shadow_uv[t[2],0]
                    uy=u*shadow_uv[t[0],1]+v*shadow_uv[t[1],1]+w*shadow_uv[t[2],1]
                    uz=u*shadow_uv[t[0],2]+v*shadow_uv[t[1],2]+w*shadow_uv[t[2],2]
                    for dy in range(-2,3):
                        for dx in range(-2,3):
                            sx=int(ux)+dx;sy=int(uy)+dy
                            if 0<=sx<ss and 0<=sy<ss and shadow[sy,sx]>uz+.00025:occlusion+=1/25
                    shade*=1-.24*occlusion
                for k in range(3):
                    base=u*color[t[0],k]+v*color[t[1],k]+w*color[t[2],k]
                    val=base*shade+(12 if typ==1 else 3)*spec+(3 if typ==0 else 0)*rim
                    img[y,x,k]=int(min(255.,max(0.,val)))
    return img

def box(lo,hi):
    a,b,c=lo;d,e,f=hi
    v=np.array([[a,b,c],[d,b,c],[d,e,c],[a,e,c],[a,b,f],[d,b,f],[d,e,f],[a,e,f]],float)
    # Separate vertices on each flat face for crisp edge normals.
    quads=[[4,5,6,7],[0,3,2,1],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
    x=v[np.array(quads)].reshape(-1,3)
    faces=np.array([[4*i,4*i+1,4*i+2] for i in range(6)]+[[4*i,4*i+2,4*i+3] for i in range(6)],np.int32)
    return x,faces

class Scene:
    def __init__(self,path,level):
        self.path=path;self.level=level
        self.meta=json.loads((path/'run.json').read_text())
        assert self.meta['completed'] and self.meta['completed_steps']==self.meta['steps'] and self.meta['level']==level
        self.x=np.load(path/'positions.npy',mmap_mode='r');self.f=np.load(path/'faces.npy').astype(np.int32)
        self.robot=np.load(path/'robot.npy',mmap_mode='r')
        self.colliders=[]
        for i in range(self.robot.shape[1]):
            m=np.load(path/f'collider_{i}.npz')
            self.colliders.append((m['vertices'],m['faces'].astype(np.int32)))
        # Very subtle rest-coordinate weave: visual texture only, identical palette at all levels.
        rest=self.x[0];weave=1+.025*np.sin(rest[:,0]*1300)*np.sin(rest[:,1]*1300)
        self.cloth_color=np.array([57.,150.,155.])[None,:]*weave[:,None]
        self.last=None

    def geometry(self,step):
        if self.last is not None and self.last[0]==step:return self.last[1]
        xs=[];fs=[];ns=[];cs=[];ks=[];offset=0
        def append(x,f,col,typ):
            nonlocal offset
            xs.append(x);fs.append(f+offset);ns.append(normals(x,f));ks.append(np.full(len(f),typ,np.int32))
            cs.append(np.broadcast_to(col,(len(x),3)).copy());offset+=len(x)
        append(np.asarray(self.x[step]),self.f,self.cloth_color,0)
        for i,((v,f),t) in enumerate(zip(self.colliders,self.robot[step])):
            append(v@t[:3,:3].T+t[:3,3],f,np.array([173.,183.,190.]) if i%4<2 else np.array([92.,107.,119.]),1)
        shadow_x=np.concatenate(xs);shadow_f=np.concatenate(fs)
        lightpos=(shadow_x-CENTER)@LB
        lightpos[:,:2]=(lightpos[:,:2]/2.2+.5)*768
        shadow=depth_map(lightpos,shadow_f)
        # Table dimensions match the simulation; thickness is a presentation surface below it.
        table,tf=box([.15,-.7,.755],[1.15,.7,.8]);append(table,tf,np.array([231.,225.,210.]),2)
        x=np.concatenate(xs);f=np.concatenate(fs);n=np.concatenate(ns);c=np.concatenate(cs);kind=np.concatenate(ks)
        uv=(x-CENTER)@LB;uv[:,:2]=(uv[:,:2]/2.2+.5)*768
        result=(x,f,n,c,kind,uv,shadow);self.last=(step,result)
        return result

    def render(self,step,elev,azim,width,height,span=.84,center=CENTER):
        x,f,n,c,kind,uv,shadow=self.geometry(step)
        el,az=np.deg2rad([elev,azim])
        view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,1.],view);right/=np.linalg.norm(right);up=np.cross(view,right)
        p=(x-center)@np.column_stack((right,up,view))
        p[:,0]=width*.5+p[:,0]*height/span;p[:,1]=height*.53-p[:,1]*height/span
        return Image.fromarray(raster(p,x,n,f,c,kind,uv,shadow,view,width,height))

def font(size,numeric=False):return ImageFont.truetype(NUMFONT if numeric else FONT,size)
FONTS={s:font(s) for s in [16,18,20,22,25,28,34,44,52]}
NFONTS={s:font(s,True) for s in [18,22,28,34,44,64]}
def text(draw,xy,label,size=22,fill='#dce6eb',numeric=False):draw.text(xy,label,font=(NFONTS if numeric else FONTS)[size],fill=fill)

def ease(x):x=np.clip(x,0,1);return x*x*(3-2*x)

def shot(t):
    if t<2.5:return 0,48,-72+8*ease(t/2.5),'序幕 · 四层衣服网格','intro'
    if t<31.5:
        s=t-2.5;step=min(END,int(round(s*120)))
        if s<11:
            elev=48;az=-68
        elif s<15:
            a=ease((s-11)/4);elev=48+37*a;az=-68-22*a
        elif s<21:
            elev=85;az=-90
        else:
            a=ease((s-21)/4);elev=85-46*a;az=-90-33*a
        return step,elev,az,'完整一折 · 四层同步','main'
    if t<41.5:
        a=(t-31.5)/10;step=int(round(1616+a*(2696-1616)))
        return step,30+23*ease(a),-75-45*a,'折叠细节 · 多机位回放','detail'
    return END,40+25*ease((t-41.5)/4),-120+55*ease((t-41.5)/4),'完成状态 · 环绕观察','end'

def phase(step):
    return next(label for end,label in [(60,'沉降'),(356,'接近与定位'),(656,'闭合抓取'),(1076,'抬升'),(1616,'平移'),(2216,'翻折'),(2696,'放下'),(3116,'释放与撤离'),(END,'静置完成')] if step<=end)

def compose(scenes,t):
    step,elev,az,title,section=shot(t)
    im=Image.new('RGB',(W,H),'#101c27');d=ImageDraw.Draw(im)
    d.rectangle((0,0,W,4),fill='#5bc4c3')
    text(d,(40,22),'CLOTH / FOUR LEVELS',18,'#78c9c7',True)
    text(d,(40,49),title,34)
    text(d,(W-400,32),f'{step/120:05.2f} / {END/120:.2f} s',34,numeric=True)
    text(d,(W-399,75),f'{phase(step)}   ·   {"细节重放" if section=="detail" else "同一物理时刻"}',18,'#97acb8')
    rects=[(40,128,912,402),(968,128,912,402),(40,564,912,402),(968,564,912,402)]
    if section=='detail':
        rects=[(1452,128,428,252),(1452,420,428,252),(1452,712,428,252),(40,128,1384,838)]
    for i,(x,y,w,h) in enumerate(rects):
        cam_el,cam_az=elev,az
        if section=='detail' and i==0:cam_el,cam_az=88,-90
        elif section=='detail' and i==1:cam_el,cam_az=32,-130
        elif section=='detail' and i==2:cam_el,cam_az=55,-60
        span=.84 if section!='detail' else (.82 if i==3 else .88)
        center=CENTER.copy()
        if section=='detail' and i==3:center=np.array([.77,0.,.87])
        elif section!='detail':
            opening=1-ease(step/600)
            span+=.1*opening;center[2]+=.08*opening
        # Supersampling changes image quality only; the mesh remains untouched.
        image=scenes[i].render(step,cam_el,cam_az,int(w*1.25),int(h*1.25),span,center)
        image=image.resize((w,h),Image.Resampling.LANCZOS)
        im.paste(image,(x,y));d=ImageDraw.Draw(im)
        # Glass-free opaque tags stay readable over both cloth and table.
        d.rounded_rectangle((x+14,y+14,x+81,y+58),radius=9,fill='#183344')
        text(d,(x+27,y+19),f'L{i}',28,'#f0f9f8',True)
        if w>500:
            count=f'{len(scenes[i].x[0]):,} 顶点  /  {len(scenes[i].f):,} 三角面'
            text(d,(x+98,y+24),count,18,'#2c4652')
        else:text(d,(x+95,y+25),f'{len(scenes[i].f):,} faces',18,'#2c4652',True)
        d.rectangle((x,y+h,x+w,y+h+2),fill='#2c4655')
    text(d,(42,992),'已完成的历史实验  /  L0–L3',20,'#e0e9ed')
    text(d,(42,1026),'保存状态直接回放 · 非本次正在运行的新版 L1',16,'#8ca1af')
    text(d,(1200,995),'L0–L2 含预览退出；L3 全步收敛',18,'#a6bac7')
    text(d,(1200,1026),'多机位 / 柔光 / 原始网格',16,'#8ca1af')
    d.rectangle((40,1058,1880,1062),fill='#30424f')
    d.rectangle((40,1058,40+int(1840*step/END),1062),fill='#66cac6')
    if section=='intro':
        # Opening stays on the actual initial meshes.
        pass
    return im,dict(step=step,elevation=elev,azimuth=az,section=section)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=json.loads((ROOT/'output/shirt_L0_L3_comparison_20261126/comparison_summary.json').read_text())
    scenes=[Scene(Path(row['run']),i) for i,row in enumerate(rows)]
    assert len({s.meta['trajectory_sha256'] for s in scenes})==1
    for i in range(1,4):
        assert Path(scenes[i].meta['lower_run']).resolve()==scenes[i-1].path.resolve()
    for name,t in [('opening',1),('lift',10),('fold',20),('detail',36),('final',44)]:
        frame,_=compose(scenes,t);frame.save(OUT/f'{name}.jpg',quality=94)
    print('Previews ready',flush=True)
    if args.preview:return
    total=int(45.5*FPS);timeline=[];start=time.time()
    path=OUT/'four_levels_multicam_1080p.mp4'
    with imageio.get_writer(path,fps=FPS,codec='libx264',quality=None,macro_block_size=2,
        ffmpeg_params=['-crf','18','-preset','medium','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart']) as writer:
        for i in range(total):
            frame,info=compose(scenes,i/FPS);writer.append_data(np.asarray(frame));timeline.append(info)
            if i%60==0:print(f'Rendered {i+1}/{total}; elapsed {time.time()-start:.1f}s',flush=True)
    report=dict(completed=True,video=str(path),size=[W,H],fps=FPS,frames=total,seconds=total/FPS,
        wall_seconds=time.time()-start,sources=rows,source_meta_sha256=[hashlib.sha256((s.path/'run.json').read_bytes()).hexdigest() for s in scenes],
        rendering='CPU only; original cloth and collider meshes, exact saved states, per-pixel depth, smooth shading normals, soft table shadows, visual-only rest-coordinate weave; no geometry smoothing or temporal state interpolation',
        sequence='2.5s opening; 29s complete synchronized fold; 10s folding detail replay with distinct cameras; 4s final camera orbit',
        historical_convergence_note='L0-L2 include preview exits. L3 strictly converged. These are NOT the currently running periodic/full-gradient L1 results.',
        timeline=timeline,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUT/'render_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Completed',path,flush=True)

if __name__=='__main__':main()
