"""Durable Windows supervisor: capture WSL exit code, then audit and render."""
import json
from pathlib import Path
import subprocess
import time
import sys
import argparse
from atomic_json import write_json

parser=argparse.ArgumentParser()
parser.add_argument('--tag',default='cipc_needles_d2mm_tip02mm_tol1e3_L0_retry_20261205')
parser.add_argument('--drag',action='store_true')
parser.add_argument('--assets',default='output/cipc_needles_d2mm_tip02mm_assets_20261205',
                    help='Prepared asset directory relative to the workspace (also accessible in WSL)')
options=parser.parse_args()
if Path(options.tag).name!=options.tag or '/' in options.tag or '\\' in options.tag:
    parser.error('Tag must be a directory name')
root=Path(__file__).resolve().parents[1]
assets=Path(options.assets)
if assets.is_absolute() or '..' in assets.parts or not (root/assets/'scene.json').is_file():
    parser.error('Assets must be an existing workspace-relative prepared directory')
tag=options.tag
out=root/'output'/tag
status=root/'output'/f'{tag}_supervisor.json'
linux_root='/mnt/c/Users/zuotian/Desktop/zengruotian/progressive_dynamics'
command=['wsl','-d','Ubuntu-22.04','--cd',linux_root,'--exec','python3',
         'scripts/cipc_run_paper_demos.py','--scene','needles',
         '--prepared-assets',assets.as_posix(),
         '--output',f'output/{tag}','--max-level','0','--steps','200',
         '--dt','.01','--friction','0','--threads','4','--tolerance','.001']
if options.drag:
    command[command.index('--steps')+1]='350'
    command+=['--drag-distance','.3','--drag-start','2','--drag-duration','1']
state=dict(status='starting',command=command,started_unix=time.time(),run=str(out))
write_json(status,state)
try:
    if out.exists():raise FileExistsError(out)
    with (root/'output'/f'{tag}.log').open('w') as log:
        process=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        state.update(status='running',pid=process.pid);write_json(status,state)
        result=process.wait()
    state.update(returncode=result,simulation_ended_unix=time.time());write_json(status,state)
    if result!=0:raise RuntimeError(f'WSL simulation exited with code {result}')
    m=json.loads((out/'run.json').read_text())
    if not m['levels'][0]['completed']:raise RuntimeError('L0 did not complete')
    state.update(status='auditing_and_rendering');write_json(status,state)
    with (out/'postprocess.log').open('w') as log:
        subprocess.run([sys.executable,str(root/'scripts/cipc_report_needles.py'),str(out),'--film'],
                       cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    state.update(status='completed',finished_unix=time.time());write_json(status,state)
except BaseException as exc:
    state.update(status='failed',error=repr(exc));write_json(status,state)
    raise
