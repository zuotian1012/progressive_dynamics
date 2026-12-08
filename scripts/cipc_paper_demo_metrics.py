"""Supplementary motion measurements for the two completed paper demos."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rotation(x,start):
    ref=x[start,:,:2]-x[start,:,:2].mean(0)
    cur=x[:,:,:2]-x[:,:,:2].mean(1)[:,None,:]
    a=np.unwrap(np.arctan2(np.sum(ref[:,0]*cur[:,:,1]-ref[:,1]*cur[:,:,0],axis=1),np.sum(ref*cur,axis=(1,2))))
    return a-a[start]


def main():
    p=argparse.ArgumentParser();p.add_argument('spin',type=Path);p.add_argument('basin',type=Path);p.add_argument('control',type=Path);a=p.parse_args()
    m=json.loads((a.spin/'run.json').read_text());c=json.loads((a.control/'run.json').read_text())
    if not m['completed'] or not c['levels'][0]['completed']:raise ValueError('Incomplete spin/control')
    for key in ('dt','steps','base','tolerance','max_newton'):
        if m['parameters'][key]!=c['parameters'][key]:raise ValueError('Control parameter mismatch')
    for key in m['material']:
        if key!='friction' and m['material'][key]!=c['material'][key]:raise ValueError('Control material mismatch')
    for name in ('mesh_0.npz','obstacle.npz'):
        x=np.load(a.spin/'assets'/name);y=np.load(a.control/'assets'/name)
        for key in x.files:np.testing.assert_array_equal(x[key],y[key])
    dt=m['parameters']['dt'];start=round(.8/dt);result=[]
    fig,ax=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for k in range(3):
        x=np.load(a.spin/f'L{k}/positions.npy');t=np.arange(len(x))*dt;r=rotation(x,start)
        ax[0].plot(t,r,label=f'L{k}');ax[1].plot(t,x[:,:,2].mean(1),label=f'L{k}, mu=0.5')
        result.append(dict(level=k,cloth_xy_best_fit_rotation_after_spin_start_rad=float(r[-1]),final_centroid_height=float(x[-1,:,2].mean())))
    x=np.load(a.control/'L0/positions.npy');r=rotation(x,start);t=np.arange(len(x))*dt
    # The freely tumbling control has a poorly conditioned XY orientation;
    # compare its height, not its projected shape angle, with the draped cloth.
    ax[1].plot(t,x[:,:,2].mean(1),'--',label='L0, mu=0')
    control=dict(cloth_xy_best_fit_rotation_after_spin_start_rad=float(r[-1]),final_centroid_height=float(x[-1,:,2].mean()))
    ax[0].set_title('Cloth XY best-fit rotation');ax[0].set_ylabel('radians since t=0.8s')
    ax[1].set_title('Cloth centroid height (cropped)');ax[1].set_ylim(-.5,1);ax[1].set_ylabel('m; no physical floor')
    bm=json.loads((a.basin/'run.json').read_text());basin=[]
    for k in range(3):
        x=np.load(a.basin/f'L{k}/positions.npy');inside=((np.linalg.norm(x[:,:,:2],axis=2)<.44)&(x[:,:,2]<.33)).mean(1)
        t=np.arange(len(x))*bm['parameters']['dt'];ax[2].plot(t,inside,label=f'L{k}')
        reached=np.flatnonzero(inside==1)
        basin.append(dict(level=k,first_saved_time_all_vertices_inside_s=float(t[reached[0]]) if len(reached) else None,final_fraction_inside=float(inside[-1])))
    ax[2].set_title('Vertices below and inside basin rim');ax[2].set_ylabel('fraction')
    for axis in ax:axis.set_xlabel('physical time (s)');axis.legend(fontsize=8);axis.grid(alpha=.2)
    out=a.spin/'film';fig.savefig(out/'motion_metrics.png',dpi=160);plt.close(fig)
    report=dict(spin=result,zero_friction_coarse_control=control,basin=basin,
        definition='Unwrapped least-squares in-plane rotation of centered XY material vertex coordinates relative to t=0.8s; shape descriptor, not angular momentum, contact torque, or stick-slip certification.',
        control_scope='Identical coarse geometry, native binary, dt, tolerance, motion and material except friction. Thread counts differ; no timing comparison. Zero-friction cloth leaves the sphere and falls without a physical floor.')
    (out/'motion_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
