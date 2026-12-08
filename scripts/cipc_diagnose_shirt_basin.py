"""Bounded step-10 replays; diagnostic counterfactuals never alter production assets."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '4'
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from cipc_diagnose_shirt import offset_vjp
import cipc_pd
import cipc_run_paper_demos as runner


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['baseline','exact-gradient','zero-friction','coarse-preview'],default='baseline')
    parser.add_argument('--capture-iterations',type=int,default=60)
    a=parser.parse_args();out=a.output.resolve();reference=a.reference.resolve()
    ref=json.loads((reference/'run.json').read_text())
    state=dict(step=0,iteration=None,proxy=None,hook=None)
    original_proxy=cipc_pd.NativeProxy
    class Proxy(original_proxy):
        correct=False
        def __call__(self,x,h,order,spd):
            if self.correct and order==1:
                y=self.transfer.position(x);g=np.asarray(self.evaluate(y,h,1,spd))
                return np.ascontiguousarray(self.transfer.U.T@g+offset_vjp(self.transfer,x,g))
            return super().__call__(x,h,order,spd)
    cipc_pd.NativeProxy=Proxy
    original_load=runner.load_native
    def load(source,build):
        J,D=original_load(source,build);real_hook=J.PDHook
        def diagnostic(event,*args):
            if state['step']!=10:return
            folder=out/'diagnostic';folder.mkdir(exist_ok=True)
            if event=='direction':
                x,d,g,iteration,gd,linear_error=args
                if iteration>=a.capture_iterations:
                    raise RuntimeError('Diagnostic capture budget reached; unfinished step not accepted')
                state['iteration']=int(iteration)
                np.savez(folder/f'iteration_{iteration:03d}.npz',x=x,direction=d,gradient=g,
                         use_gradient_descent=gd,linear_relative_error=linear_error)
                entry=dict(event=event,iteration=int(iteration),use_gradient_descent=bool(gd),
                           linear_relative_error=float(linear_error))
                if iteration in (0,20,34,35,36,37,38,39,50):
                    proxy=state['proxy'];n=proxy.transfer.U.shape[1];xc=x[:n];dc=d[:n]
                    y=proxy.transfer.position(xc);fg=np.asarray(proxy.evaluate(y,.02,1,True))
                    correction=offset_vjp(proxy.transfer,xc,fg)
                    missing=float(np.sum(correction*dc))
                    frozen=float(np.sum((proxy.transfer.U.T@fg)*dc))
                    analytic=float(np.sum(fg*proxy.transfer.velocity(xc,dc)))
                    fd=[]
                    for epsilon in (1e-2,1e-3,1e-4):
                        ep=float(proxy.evaluate(proxy.transfer.position(xc+epsilon*dc),.02,0,True))
                        em=float(proxy.evaluate(proxy.transfer.position(xc-epsilon*dc),.02,0,True))
                        fd.append(dict(epsilon=epsilon,slope=(ep-em)/(2*epsilon)))
                    entry.update(assembled_slope=float(np.sum(g*d)),offset_slope=missing,
                                 full_energy_slope=float(np.sum(g*d))+(0 if proxy.correct else missing),
                                 fine_frozen_slope=frozen,fine_exact_slope=analytic,fine_fd=fd,
                                 vjp_jvp_error=abs(analytic-frozen-missing))
            else:
                energy,valid,alpha=args
                entry=dict(event=event,iteration=state['iteration'],energy=float(energy),valid=bool(valid),alpha=float(alpha))
            with (folder/'events.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
        class Hook:
            def __init__(self,X,n,proxy,budget):
                self.real=real_hook(X,n,proxy,budget);self.proxy=proxy;state['proxy']=proxy
                state['hook']=self.real
                self.real.set_diagnostic(diagnostic)
            def configure_preview(self,*args):
                self.real.configure_preview(*args)
            def preview_info(self):
                return self.real.preview_info()
            def set_prediction(self,prediction):
                state['step']+=1
                self.proxy.correct=a.mode=='exact-gradient' and state['step']>=10
                if a.mode=='coarse-preview':self.real.configure_preview(0,2,1e-8 if state['step']>=10 else 0.)
                self.real.set_prediction(prediction)
        J.PDHook=Hook
        if a.mode=='zero-friction':
            advance=D.FEMDiscreteShellBase.advance_one_time_step
            def no_friction(sim,dt):
                if sim.current_frame>=10:
                    sim.mu=0.
                    for i in range(len(sim.muComp)):sim.muComp[i]=0.
                return advance(sim,dt)
            D.FEMDiscreteShellBase.advance_one_time_step=no_friction
        return J,D
    runner.load_native=load
    sys.argv=['diagnostic','--scene','basin','--output',str(out),'--prepared-assets',str(reference/'assets'),
              '--max-level','0','--steps','10','--dt','.02','--friction','.3','--threads','4',
              '--max-newton',str(max(100,a.capture_iterations+1)),'--tolerance','.001']
    error=None
    try:runner.main()
    except RuntimeError as exc:
        error=str(exc)
        if not error.startswith('Diagnostic capture budget'):raise
    finally:
        if out.exists():
            preview=dict(state['hook'].preview_info())
            if preview['stopped']:
                path=out/'run.json';record=json.loads(path.read_text())
                last=record['levels'][0]['steps'][-1]
                last.update(converged=False,preview_stop=True,accepted_by='coarse_preview',preview_info=preview)
                path.write_text(json.dumps(record,indent=2))
            replay=np.load(out/'L0/positions.npy',mmap_mode='r')
            previous=np.load(reference/'L0/positions.npy',mmap_mode='r')
            diff=float(np.max(np.abs(replay[:10]-previous[:10])))
            metadata=dict(mode=a.mode,target_step=10,capture_iterations=a.capture_iterations,
                          error=error,pre_target_max_difference_m=diff,reference=str(reference),preview=preview,
                          script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          note='Bounded diagnosis only. Exact gradient / zero friction change target step only, not production model.')
            (out/'diagnostic_mode.json').write_text(json.dumps(metadata,indent=2))
            print(json.dumps(metadata),flush=True)
            assert diff<1e-12,'Replay prehistory diverged'


if __name__=='__main__':main()
