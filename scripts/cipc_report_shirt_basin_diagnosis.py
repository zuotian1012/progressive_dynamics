"""Summarize the stopped production run and bounded causal replays."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json, re, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/cipc_shirt_basin_diagnosis_20261203'
REF=ROOT/'output/cipc_shirt_basin_mu03_tol1e3_20261203'


def main():
    meta=json.loads((REF/'run.json').read_text())
    log=(ROOT/'output/cipc_shirt_basin_mu03_tol1e3_20261203_launch/stdout.log').read_text()
    last=log.split('Xn and Xtilde prepared')[-1]
    rows=[];start=0
    for match in re.finditer(r'PNIter(\d+): Newton res = ([\deE+.-]+), tol = ([\deE+.-]+)',last):
        segment=last[start:match.start()]
        rows.append(dict(iteration=int(match[1])+1,residual=float(match[2]),gd='use gradient descent' in segment))
        start=match.end()
    events=[json.loads(s) for s in (OUT/'baseline/diagnostic/events.jsonl').read_text().splitlines()]
    direction=next(e for e in events if e['event']=='direction' and e['iteration']==36)
    trials=[e for e in events if e['event']=='energy' and e['iteration']==36]
    before=[e['energy'] for e in events if e['event']=='energy' and e['iteration']==35][-1]
    fit=[e for e in trials if 1e-4<=e['alpha']<=1e-2]
    alpha=np.array([e['alpha'] for e in fit]);delta=np.array([e['energy']-before for e in fit])
    slope=float(np.polynomial.polynomial.polyfit(alpha,delta,2)[1])
    exact=json.loads((OUT/'exact_gradient/run.json').read_text())
    exact_mode=json.loads((OUT/'exact_gradient/diagnostic_mode.json').read_text())
    baseline_mode=json.loads((OUT/'baseline/diagnostic_mode.json').read_text())
    assert baseline_mode['pre_target_max_difference_m']==0 and exact_mode['pre_target_max_difference_m']==0
    target=next((s for s in exact['levels'][0]['steps'] if s['step']==10),None)
    exact_events=[json.loads(s) for s in (OUT/'exact_gradient/diagnostic/events.jsonl').read_text().splitlines()]
    exact_gd=sum(e['event']=='direction' and e['use_gradient_descent'] for e in exact_events)
    exact_rows=np.loadtxt(OUT/'exact_gradient/L0/raw/residual.txt')
    exact_rows=exact_rows[np.where(exact_rows[:,0]==1)[0][-1]:]
    linear_errors=[float(v) for v in re.findall(r'linear solve relErr = ([\deE+.-]+)',last)]
    report=dict(production_status=meta['status'],production_completed_steps=9,stopped_step=10,
        stopped_step_iterations=len(rows),gd_iterations=sum(r['gd'] for r in rows),
        friction_outer_updates_in_stopped_step=last.count('friction updated'),
        native_newton_residual_definition='norm(direction)/(dt*sqrt(free_nodes)); GD diagnostic values cannot certify Newton convergence.',
        linear_solve_relative_error_range=[min(linear_errors),max(linear_errors)],
        causal_direction=direction,causal_iteration_one_based=37,
        full_energy_slope_from_line_search_fit=slope,
        fit_relative_error=abs(slope-direction['full_energy_slope'])/abs(slope),
        first_trial_alpha=trials[0]['alpha'],accepted_trial_alpha=trials[-1]['alpha'],
        all_causal_trials_feasible=all(e['valid'] for e in trials),
        baseline_pre_target_difference_m=baseline_mode['pre_target_max_difference_m'],
        exact_gradient_pre_target_difference_m=exact_mode['pre_target_max_difference_m'],
        exact_gradient_target_step=target,exact_gradient_captured_iterations=len(exact_rows),
        exact_gradient_gd_iterations=exact_gd,exact_gradient_final_residual=float(exact_rows[-1,-1]),
        diagnosis='Frozen-offset proxy gradient is not the derivative of the full nonlinear PSQ line-search energy. At the stalled iterate the missing offset derivative reverses the directional derivative sign; native Newton/GD fallback repeats.',
        scope='Exact-gradient replay changes only step 10 and is a diagnostic variant, not a replacement for the paper algorithm or a complete demo.',
        recommendation='Wire the existing coarse no-descent preview stop into the basin runner, record it separately from convergence, and retain strict finest-level convergence. Do not loosen tolerance again.',
        sources=dict(cipc_supplement='https://ipc-sim.github.io/C-IPC/file/supp.pdf#page=4',
                     native_source=str(ROOT/'external/Codim-IPC-main/Library/FEM/Shell/IMPLICIT_EULER.h'),
                     pd_section_4_6=str(ROOT/'tmp/pdfs/paper2.txt')))
    if (OUT/'coarse_preview/diagnostic_mode.json').exists():
        import ipctk
        ipctk.set_num_threads(1)
        pm=json.loads((OUT/'coarse_preview/diagnostic_mode.json').read_text())
        pr=json.loads((OUT/'coarse_preview/run.json').read_text())
        step=pr['levels'][0]['steps'][-1]
        x=np.load(OUT/'coarse_preview/L0/positions.npy')[-1]
        ob=np.load(REF/'assets/obstacle.npz');mesh=np.load(REF/'assets/mesh_0.npz')
        vertices=np.concatenate([x,ob['vertices']]);faces=np.concatenate([mesh['faces'],ob['faces']+len(x)])
        edges=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
        cm=ipctk.CollisionMesh(vertices,edges.astype(np.int32),faces.astype(np.int32))
        intersects=bool(ipctk.has_intersections(cm,vertices))
        snapshot=np.load(OUT/'baseline/diagnostic/iteration_036.npz')['x'][:len(x)]
        difference=float(np.max(np.abs(x-snapshot)))
        assert step['step']==10 and step['preview_stop'] and not step['converged']
        assert pm['pre_target_max_difference_m']==0 and difference==0 and not intersects
        report['coarse_preview_single_step']=dict(step=step,prehistory_max_difference_m=pm['pre_target_max_difference_m'],
            restored_pre_search_position_max_difference_m=difference,combined_static_intersections=intersects,
            gamma_note='1e-8 is the existing experimental threshold, not a verified paper parameter.')
    (OUT/'diagnosis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout='constrained')
    for gd,color,label in [(False,'#d15b2a','Newton direction'),(True,'#3478b0','GD fallback (not Newton convergence)')]:
        pts=[r for r in rows if r['gd']==gd]
        axes[0].semilogy([r['iteration'] for r in pts],[r['residual'] for r in pts],'.',ms=2.8,color=color,label=label)
    axes[0].axhline(.001,color='#555555',ls='--',label='Tolerance 1e-3')
    axes[0].set(xlabel='Iteration in step 10',ylabel='Logged direction measure',title='Stopped production run: alternating solver modes')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    baseline=np.loadtxt(OUT/'baseline/L0/raw/residual.txt');baseline=baseline[np.where(baseline[:,0]==1)[0][-1]:]
    axes[1].semilogy(baseline[:,0],baseline[:,-1],'.-',ms=3,label='Frozen-offset baseline (bounded capture)',color='#d15b2a')
    axes[1].semilogy(exact_rows[:,0],exact_rows[:,-1],'.-',ms=3,label='Full gradient (160-iteration diagnostic cap)',color='#238665')
    axes[1].axhline(.001,color='#555555',ls='--')
    axes[1].set(xlabel='Iteration in step 10',ylabel='Logged direction measure',title='Identical steps 1-9; gradient-only counterfactual')
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.savefig(OUT/'residual_diagnosis.png',dpi=170);plt.close(fig)
    print(json.dumps({k:report[k] for k in ['stopped_step_iterations','gd_iterations','linear_solve_relative_error_range','full_energy_slope_from_line_search_fit','fit_relative_error','exact_gradient_target_step']},indent=2))


if __name__=='__main__':main()
