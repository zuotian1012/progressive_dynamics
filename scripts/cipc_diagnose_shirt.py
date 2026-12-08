"""Replay the short pre-contact history and instrument one failing native step.

Optional exact-gradient mode is a diagnostic counterfactual, NOT the paper's
frozen-offset method and never changes the production runner's default.
"""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_PROC_BIND']='false'
import numpy as np
from cipc_run_pd import ROOT


def offset_vjp(transfer,x,fine_gradient):
    """Analytic transpose derivative of n(x)*gamma + R(x)*t."""
    tri=x[transfer.faces]
    F=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)@transfer.inv_dm
    left,sigma,vt=np.linalg.svd(F,full_matrices=False)
    R=left@vt;n=np.cross(R[:,:,0],R[:,:,1])
    Sinv=(vt.transpose(0,2,1)/sigma[:,None,:])@vt
    normal_adjoint=np.zeros_like(n);rotation_adjoint=np.zeros_like(R)
    np.add.at(normal_adjoint,transfer.anchors,fine_gradient*transfer.gamma[:,None])
    np.add.at(rotation_adjoint,transfer.anchors,fine_gradient[:,:,None]*transfer.tangent[:,None,:])
    q=np.einsum('fij,fi->fj',rotation_adjoint,n)-np.einsum('fij,fi->fj',R,normal_adjoint)
    gradF=n[:,:,None]*np.einsum('fij,fj->fi',Sinv,q)[:,None,:]
    c=np.sum(rotation_adjoint[:,:,0]*R[:,:,1]-rotation_adjoint[:,:,1]*R[:,:,0],axis=1)/sigma.sum(axis=1)
    gradF[:,:,0]+=c[:,None]*R[:,:,1];gradF[:,:,1]-=c[:,None]*R[:,:,0]
    gradDs=gradF@transfer.inv_dm.transpose(0,2,1)
    result=np.zeros_like(x)
    np.add.at(result,transfer.faces[:,1],gradDs[:,:,0])
    np.add.at(result,transfer.faces[:,2],gradDs[:,:,1])
    np.add.at(result,transfer.faces[:,0],-gradDs.sum(axis=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['baseline','exact-gradient','zero-friction'],default='baseline')
    p.add_argument('--target-step',type=int,default=20);p.add_argument('--capture-iterations',type=int,default=40)
    a=p.parse_args();out=a.output.resolve();ref=json.loads((a.reference/'run.json').read_text())
    os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_PROC_BIND']='false'
    import cipc_pd
    import cipc_run_shirt as runner
    original_proxy=cipc_pd.NativeProxy;original_load=runner.load_native
    state=dict(step=0,iteration=None,mode=a.mode)
    class Proxy(original_proxy):
        correct=False
        def __call__(self,x,h,order,spd):
            if self.correct and order==1:
                y=self.transfer.position(x);g=np.asarray(self.evaluate(y,h,1,spd))
                return np.ascontiguousarray(self.transfer.U.T@g+offset_vjp(self.transfer,x,g))
            return super().__call__(x,h,order,spd)
    cipc_pd.NativeProxy=Proxy
    def load(source,build):
        J,D=original_load(source,build);real_hook=J.PDHook
        def diagnostic(event,*args):
            if event=='direction':
                x,d,g,iteration,gd,linear_error=args
                if iteration==0:state['step']+=1
                if state['step']!=a.target_step:return
                if iteration>=a.capture_iterations:raise RuntimeError('Diagnostic capture budget reached; not accepted')
                state['iteration']=int(iteration)
                folder=out/'diagnostic';folder.mkdir(exist_ok=True)
                np.savez(folder/f'iteration_{iteration:03d}.npz',x=x,direction=d,gradient=g,
                         use_gradient_descent=gd,linear_relative_error=linear_error)
                entry=dict(event=event,iteration=int(iteration),use_gradient_descent=bool(gd),linear_relative_error=float(linear_error))
            elif state['step']==a.target_step:
                energy,valid,alpha=args
                entry=dict(event=event,iteration=state['iteration'],energy=float(energy),valid=bool(valid),alpha=float(alpha))
            else:return
            with (out/'diagnostic/events.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
        class Hook:
            def __init__(self,X,n,proxy,budget):
                self.real=real_hook(X,n,proxy,budget);self.proxy=proxy;self.real.set_diagnostic(diagnostic)
            def set_prediction(self,prediction):
                self.proxy.correct=a.mode=='exact-gradient' and state['step']+1>=a.target_step
                self.real.set_prediction(prediction)
        J.PDHook=Hook
        if a.mode=='zero-friction':
            advance=D.FEMDiscreteShellBase.advance_one_time_step
            def no_friction(sim,dt):
                if sim.current_frame>=a.target_step:
                    sim.mu=0.
                    for i in range(len(sim.muComp)):sim.muComp[i]=0.
                return advance(sim,dt)
            D.FEMDiscreteShellBase.advance_one_time_step=no_friction
        return J,D
    runner.load_native=load
    args=ref['parameters'].copy()
    for key in ('inputs','assets'):args[key]=Path(args[key])
    args.update(output=out,source=Path('/opt/cipc-diagnostic/source'),build=Path('/opt/cipc-diagnostic/build'),
        elastic_model='psq',steps=a.target_step,max_newton=a.capture_iterations+1)
    try:runner.run(argparse.Namespace(**args))
    finally:
        if out.exists():
            (out/'diagnostic_mode.json').write_text(json.dumps(dict(mode=a.mode,target_step=a.target_step,
                reference=str(a.reference.resolve()),note='Counterfactual modes modify only target step; not a production model or paper reproduction'),indent=2))


if __name__=='__main__':main()
