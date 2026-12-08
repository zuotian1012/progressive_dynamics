"""Compare native stopping shirt-drop runs without conflating Direct and PSQ."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('runs',type=Path,nargs='+')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    records=[]
    for root in a.runs:
        m=json.loads((root/'run.json').read_text())
        report=root/('report' if m['completed'] else 'report_prefix')/'audit.json'
        audit=json.loads(report.read_text())
        count=m['completed_steps'];dt=m['dt']
        x=np.load(root/'positions.npy',mmap_mode='r')[:count+1]
        label=('Direct' if m.get('elastic_model')=='direct' else 'PSQ')+f' dt=1/{round(1/dt)}'
        axes[0].plot(np.arange(count+1)*dt,x[:,:,2].max(axis=1),label=label)
        counters=np.loadtxt(root/'raw/counter.txt',ndmin=2)[:count]
        residual=np.loadtxt(root/'raw/residual.txt',ndmin=2)
        unfinished=residual[int(counters[:,0].sum()):]
        if len(unfinished):
            axes[1].semilogy(unfinished[:,0],unfinished[:,-1],label=label,linewidth=1)
        records.append(dict(run=str(root.resolve()),label=label,completed=m['completed'],status=m['status'],
            completed_steps=count,attempting_step=m.get('attempting_step'),physical_time=count*dt,
            unfinished_logged_iterations=len(unfinished),native_error=m.get('error'),
            operator_stop_reason=m.get('operator_stop_reason'),audit=audit))
    axes[0].set(xlabel='Physical time (s)',ylabel='Highest cloth vertex (m)',title='Saved trajectories only')
    axes[0].legend();axes[0].grid(alpha=.2)
    axes[1].axhline(.001,color='black',linestyle='--',label='Native Newton tolerance 1e-3')
    axes[1].set(xlabel='Iteration in unfinished step',ylabel='Logged direction measure',
                title='PSQ stagnation (includes gradient-descent fallback)')
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.savefig(a.output/'comparison.png',dpi=160);plt.close(fig)
    summary=dict(runs=records,interpretation='Direct and PSQ use different elastic discretizations. Direct success is not PSQ validation. Small logged gradient-descent directions are not native Newton convergence.',
                 acceptance='Native C-IPC stopping; last-three actual residual statistics are diagnostic only',
                 tolerance_reference='PD 2024, page 9, section 4.6: 1e-3 using Li et al. 2021 measure')
    (a.output/'comparison.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
