"""Finite-difference native elasticity and full PSQ derivatives at saved iterates."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
from scipy.sparse import load_npz,coo_matrix
from cipc_run_pd import ROOT,load_native,make_scene
from progressive.prolongation import ShellProlongation
from cipc_pd import NativeProxy
from cipc_diagnose_shirt import offset_vjp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--capture',type=Path)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((a.reference/'run.json').read_text());args=argparse.Namespace(**meta['parameters'])
    assets=Path(args.assets);inputs=Path(args.inputs)
    c=np.load(assets/'mesh_1.npz');f=np.load(assets/'mesh_3.npz');n=len(c['vertices'])
    transfer=ShellProlongation(c['vertices'],f['vertices'],c['faces'],
        load_npz(assets/'map_2_3.npz')@load_npz(assets/'map_1_2.npz'),np.load(assets/'anchors_1_3.npy'))
    J,D=load_native(Path('/opt/cipc-pd-hessian-v2/source'),Path('/opt/cipc-pd-hessian-v2/build'))
    sys.argv=['cipc_state_audit'];os.chdir(out);(out/'output').mkdir(exist_ok=True)
    sim=make_scene(J,D,out/'native',inputs/'cloth_3.obj',None,args,proxy=True)
    evaluate=lambda y,h,order,spd:J.pd_shell(sim,np.ascontiguousarray(y),h,order,spd)
    proxy=NativeProxy(transfer,evaluate)
    capture=np.load(a.capture.resolve()) if a.capture else None
    x=capture['x'][:n] if capture else np.load(a.reference.resolve()/'failed_iterate.npy')[:n]
    h=args.dt;y=transfer.position(x);offset=transfer.offset(x)
    gf=np.asarray(evaluate(y,h,1,False));frozen=transfer.U.T@gf;correction=offset_vjp(transfer,x,gf)
    rng=np.random.default_rng(88);directions={'random':rng.normal(size=x.shape),'negative_frozen_elastic_gradient':-frozen}
    if capture is not None:directions['native_search_direction']=capture['direction'][:n]
    records={}
    row,col,vals=proxy(x,h,2,False);H=coo_matrix((vals,(row,col)),shape=(x.size,x.size)).tocsr()
    for name,d in directions.items():
        d=d/np.linalg.norm(d);pd=transfer.velocity(x,d);ud=transfer.U@d
        predicted_frozen=float(np.sum(frozen*d));predicted_full=float(np.sum((frozen+correction)*d))
        numbers=[]
        for eps in (1e-5,1e-6,1e-7):
            ef=(evaluate(transfer.U@(x+eps*d)+offset,h,0,False)-evaluate(transfer.U@(x-eps*d)+offset,h,0,False))/(2*eps)
            ep=(evaluate(transfer.position(x+eps*d),h,0,False)-evaluate(transfer.position(x-eps*d),h,0,False))/(2*eps)
            numbers.append(dict(epsilon=eps,frozen_fd=ef,full_fd=ep))
        eps=1e-6
        gplus=transfer.U.T@np.asarray(evaluate(y+eps*ud,h,1,False))
        gminus=transfer.U.T@np.asarray(evaluate(y-eps*ud,h,1,False))
        hfd=((gplus-gminus)/(2*eps)).ravel();hd=H@d.ravel()
        records[name]=dict(predicted_frozen=predicted_frozen,predicted_full=predicted_full,
            offset_contribution=float(np.sum(correction*d)),finite_differences=numbers,
            hessian_frozen_relative_error=float(np.linalg.norm(hfd-hd)/max(np.linalg.norm(hfd),1e-30)),
            exact_vjp_jvp_dot_error=float(abs(np.sum((frozen+correction)*d)-np.sum(gf*pd))))
    energy=evaluate(y,h,0,False)
    result=dict(reference=str(a.reference),capture=str(a.capture),energy=energy,
        half_dt_energy_ratio=evaluate(y,h/2,0,False)/energy,
        half_dt_gradient_relative_error=float(np.linalg.norm(np.asarray(evaluate(y,h/2,1,False))*4-gf)/np.linalg.norm(gf)),
        frozen_elastic_gradient_norm=float(np.linalg.norm(frozen)),offset_gradient_norm=float(np.linalg.norm(correction)),
        full_elastic_gradient_norm=float(np.linalg.norm(frozen+correction)),directions=records)
    if capture is not None:
        direction=capture['direction'];gradient=capture['gradient']
        approx=float(np.sum(direction*gradient));missing=float(np.sum(direction[:n]*correction))
        result['total_objective']=dict(approximate_directional_derivative=approx,missing_offset_derivative=missing,
            full_directional_derivative=approx+missing,linear_relative_error=float(capture['linear_relative_error']),
            use_gradient_descent=bool(capture['use_gradient_descent']))
    (out/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
