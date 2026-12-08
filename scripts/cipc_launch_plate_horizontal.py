"""Durable supervisor: simulate all three levels with all contact disabled."""
import json
from pathlib import Path
import subprocess
import sys
import time
from atomic_json import write_json


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/'output/cipc_plate_horizontal_cloth_20261208'
    parent=root/'output/cipc_plate_friction0_uniformkappa_20261207'
    status=out.with_name(out.name+'_supervisor.json')
    assert not out.exists() and not status.exists()
    assert json.loads((parent/'control_audit.json').read_text())['passed']
    state=dict(status='initializing',run=str(out),reference_run=str(parent),horizontal_cloth=True,steps=50,dt=.01,
               friction=0.,tolerance_by_level={'0':1e-4,'1':1e-4,'2':1e-4},started_unix=time.time())
    def save():write_json(status,state)
    save()
    try:
        command=['wsl','-d','Ubuntu-22.04','--cd','/mnt/c/Users/zuotian/Desktop/zengruotian/progressive_dynamics',
                 '--exec','python3','scripts/cipc_run_plate_friction_control.py','--output','output/'+out.name,
                 '--steps','50','--friction','0','--reference','output/'+parent.name,'--refined-tolerance','0.0001','--horizontal-cloth']
        state.update(status='running',command=command);save()
        with out.with_suffix('.log').open('w') as log:
            proc=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT);state['pid']=proc.pid
            while proc.poll() is None:
                state['heartbeat_unix']=time.time()
                try:
                    m=json.loads((out/'run.json').read_text());state.update(current_level=m['current_level'],
                        accepted_steps={str(r['level']):r['completed_steps'] for r in m['levels']})
                except (FileNotFoundError,PermissionError,json.JSONDecodeError):pass
                save();time.sleep(5)
        state['returncode']=proc.returncode;save()
        if proc.returncode:raise RuntimeError(f'CIPC exited {proc.returncode}')
        assert json.loads((out/'run.json').read_text())['completed']
        state['status']='auditing';save()
        for script in ('cipc_audit_plate_control.py','report_cipc_plate_horizontal.py','cipc_render_plate_comparison.py'):
            state['postprocess']=script;save()
            with (out/(script+'.log')).open('w') as log:
                subprocess.run([sys.executable,str(root/'scripts'/script),str(out)],cwd=root,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(status='completed',finished_unix=time.time(),accepted_steps={'0':50,'1':50,'2':50});save()
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),finished_unix=time.time());save();raise


if __name__=='__main__':main()
