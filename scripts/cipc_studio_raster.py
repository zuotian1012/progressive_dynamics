"""Studio renderer derived from render_shirt_cinematic; 4 mm shadow bias avoids self-shadow acne. Shading only."""
import math
import numpy as np
from numba import njit

@njit(cache=True)
def studio_raster(p,world,norm,f,color,kind,shadow_uv,shadow,view,width,height,light_from_below=False,material_bary=None,twist_material_xy=None):
    img=np.empty((height,width,3),np.uint8)
    zbuf=np.full((height,width),-1e10)
    for y in range(height):
        for x in range(width):
            vignette=1-.045*((x-width*.5)**2/(width*.5)**2+(y-height*.4)**2/(height*.8)**2)
            for k in range(3):img[y,x,k]=int((237 if k==0 else 239 if k==1 else 238)*vignette)
    light=np.array([-.36650833,-.44795462,.81446296])
    if light_from_below:light=np.array([-.36650833,-.44795462,-.81446296])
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
                if typ==0 and material_bary is not None:
                    # Original-face barycentrics survive clipping: show only
                    # original mesh edges, never cutaway triangulation edges.
                    for edge in range(3):
                        ba=material_bary[t[0],edge];bb=material_bary[t[1],edge];bc=material_bary[t[2],edge]
                        q=u*ba+v*bb+w*bc
                        gx=((ba-bc)*(b[1]-c[1])+(bb-bc)*(c[1]-a[1]))/den
                        gy=((ba-bc)*(c[0]-b[0])+(bb-bc)*(a[0]-c[0]))/den
                        grad=math.sqrt(gx*gx+gy*gy)
                        if grad>1e-12 and q/grad<.65:
                            shade*=.60
                            break
                occlusion=0.
                if typ==2:
                    ux=u*shadow_uv[t[0],0]+v*shadow_uv[t[1],0]+w*shadow_uv[t[2],0]
                    uy=u*shadow_uv[t[0],1]+v*shadow_uv[t[1],1]+w*shadow_uv[t[2],1]
                    uz=u*shadow_uv[t[0],2]+v*shadow_uv[t[1],2]+w*shadow_uv[t[2],2]
                    for dy in range(-2,3):
                        for dx in range(-2,3):
                            sx=int(ux)+dx;sy=int(uy)+dy
                            if 0<=sx<ss and 0<=sy<ss and shadow[sy,sx]>uz+.004:occlusion+=1/25
                    shade*=1-.24*occlusion
                material_color=(44.,143.,145.)
                gold=0.
                if typ==0 and twist_material_xy is not None:
                    # Evaluate the same rest-space pattern per fragment, instead
                    # of interpolating a mesh-dependent set of colored vertices.
                    mx=u*twist_material_xy[t[0],0]+v*twist_material_xy[t[1],0]+w*twist_material_xy[t[2],0]
                    ya=twist_material_xy[t[0],1];yb=twist_material_xy[t[1],1];yc=twist_material_xy[t[2],1]
                    my=u*ya+v*yb+w*yc
                    if my>.025:material_color=(71.,161.,168.)
                    elif my<-.025:material_color=(31.,111.,133.)
                    # One-pixel coverage ramp keeps the 26 mm material stripe
                    # antialiased without making its width depend on mesh spacing.
                    gx=((ya-yc)*(b[1]-c[1])+(yb-yc)*(c[1]-a[1]))/den
                    gy=((ya-yc)*(c[0]-b[0])+(yb-yc)*(a[0]-c[0]))/den
                    footprint=max(abs(gx)+abs(gy),1e-15)
                    gold=min(1.,max(0.,(.013-abs(my))/footprint+.5))
                    if abs(mx)>=.475:
                        material_color=(82.,89.,100.);gold=0.
                for k in range(3):
                    base=u*color[t[0],k]+v*color[t[1],k]+w*color[t[2],k]
                    if typ==0 and twist_material_xy is not None:
                        base=material_color[k]*(1-gold)+(222.,194.,114.)[k]*gold
                    val=base*shade+(12 if typ==1 else 3)*spec+(3 if typ==0 else 0)*rim
                    img[y,x,k]=int(min(255.,max(0.,val)))
    return img
