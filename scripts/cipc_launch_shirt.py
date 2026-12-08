"""One-shot Windows supervisor for the authorized C-IPC L1 folding run.

Tracks this process only; does not schedule future runs. Produces a report when
the native process exits, and never labels an abnormal exit as successful.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]


def linux(path):
    p=Path(path).resolve();return '/mnt/'+p.drive[0].lower()+p.as_posix()[2:]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',default='/opt/cipc-pd-hessian-v2/source');p.add_argument('--build',default='/opt/cipc-pd-hessian-v2/build')
    p.add_argument('--threads',type=int,default=4);p.add_argument('--preview-gamma',type=float,default=1e-8)
    a=p.parse_args();out=a.output.resolve()
    if out.exists():raise FileExistsError(out)
    from cipc_preflight_fold import preflight
    checked=preflight();out.with_suffix('.preflight.json').write_text(json.dumps(checked,indent=2))
    import hashlib,shutil
    snapshot=out.with_suffix('.source');snapshot.mkdir()
    source_files=['scripts/cipc_launch_shirt.py','scripts/cipc_preflight_fold.py','scripts/cipc_run_shirt.py',
        'scripts/cipc_pd.py','scripts/cipc_run_pd.py','scripts/cipc_shirt_parent.py','scripts/cipc_report_shirt.py',
        'progressive/prolongation.py','progressive/integrators.py','native/cipc/pd_hooks.h']
    source_hashes={}
    for name in source_files:
        src=ROOT/name;dst=snapshot/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        source_hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
    assets=ROOT/'output/shirt_four_level_corrected_20261130/assets'
    command=['wsl.exe','-d','Ubuntu-22.04','--exec','python3',linux(ROOT/'scripts/cipc_run_shirt.py'),
        '--inputs',linux(ROOT/'output/cipc_shirt_L1_inputs_20261201'),'--assets',linux(assets),
        '--output',linux(out),'--source',a.source,'--build',a.build,
        '--steps','3476','--max-newton','1500','--level','1','--elastic-model','psq',
        '--threads',str(a.threads),'--tolerance','.001','--preview-gamma',str(a.preview_gamma)]
    plan=json.loads((ROOT/'output/shirt_L0_grasp_20261117/laydown_v2/plan.json').read_text())
    status_path=out.with_suffix('.supervisor.json')
    status=dict(status='launching',command=command,started_utc=datetime.now(timezone.utc).isoformat(),
        stages=plan['stages_physical_steps'],scope='Full first fold including release, retreat and observation; L1 only',
        gpu_compute=False,threads=a.threads,preview_gamma=a.preview_gamma,source_snapshot=str(snapshot),
        source_hashes=source_hashes,preflight_passed=checked['passed'])
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat()
        tmp=status_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(status,indent=2));tmp.replace(status_path)
    save()
    with out.with_suffix('.log').open('wb') as log:
        proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        status.update(status='running',windows_child_pid=proc.pid);save()
        while proc.poll() is None:
            try:
                meta=json.loads((out/'run.json').read_text())
                status.update(completed_steps=meta['completed_steps'],attempting_step=meta.get('attempting_step'),native_status=meta['status'])
                status['stage']='settling' if meta['completed_steps']<60 else next(
                    (name for name,end in plan['stages_physical_steps'].items() if meta['completed_steps']<end),'finished')
                status['wall_seconds']=meta.get('wall_seconds',0)
                status['strictly_converged_steps']=meta.get('strictly_converged_steps',0)
                status['preview_stopped_steps']=meta.get('preview_stopped_steps',0)
            except (OSError,ValueError):pass
            save();time.sleep(15)
    status['native_exit_code']=proc.returncode
    meta=json.loads((out/'run.json').read_text()) if (out/'run.json').exists() else {}
    completed=proc.returncode==0 and meta.get('completed',False)
    status.update(status='reporting',completed=completed,completed_steps=meta.get('completed_steps',0));save()
    if meta.get('completed_steps',0):
        report=[sys.executable,str(ROOT/'scripts/cipc_report_shirt.py'),str(out),'--assets',str(assets)]
        if not completed:report.append('--accepted-prefix')
        with out.with_suffix('.report.log').open('wb') as log:
            import os
            report_env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            r=subprocess.run(report,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=report_env)
        status['report_exit_code']=r.returncode
    status.update(status=('completed' if status.get('report_exit_code')==0 else 'simulation_completed_report_failed') if completed else 'failed',
        finished_utc=datetime.now(timezone.utc).isoformat())
    save()


if __name__=='__main__':main()
