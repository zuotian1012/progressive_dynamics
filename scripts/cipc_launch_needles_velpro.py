"""Run L1 and L2 VelPro sequentially, auditing each level before continuing."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from atomic_json import write_json

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tag',default='cipc_needles_two_corner_drag_velpro_L12_20261205')
parser.add_argument('--assets',default='output/cipc_needles_d2mm_tip02mm_assets_20261205')
parser.add_argument('--parent',default='output/cipc_needles_two_corner_drag_L0_20261205')
parser.add_argument('--contact-audit',action='store_true',help='Audit clearance, convergence and reconstructed linear paths for each level')
options=parser.parse_args()
if Path(options.tag).name!=options.tag or '/' in options.tag or '\\' in options.tag:
    parser.error('Tag must be a directory name')
for value,required in ((options.assets,'scene.json'),(options.parent,'run.json')):
    path=Path(value)
    if path.is_absolute() or '..' in path.parts or not (root/path/required).is_file():
        parser.error('Assets and parent must be existing workspace-relative directories')
tag=options.tag
out=root/'output'/tag
if out.exists():raise FileExistsError(out)
state_path=root/'output'/f'{tag}_supervisor.json'
state=dict(status='initializing',started_unix=time.time(),run=str(out),levels=[])
write_json(state_path,state)
try:
    if out.exists():raise FileExistsError(out)
    for level in (1,2):
        command=['wsl','-d','Ubuntu-22.04','--cd','/mnt/c/Users/zuotian/Desktop/zengruotian/progressive_dynamics',
            '--exec','python3','scripts/cipc_run_paper_demos.py','--scene','needles',
            '--prepared-assets',Path(options.assets).as_posix(),
            '--output',f'output/{tag}','--import-parent',Path(options.parent).as_posix(),
            '--start-level',str(level),'--max-level',str(level),'--method','velpro',
            '--steps','350','--dt','.01','--friction','0','--threads','4','--tolerance','.001',
            '--drag-distance','.3','--drag-start','2','--drag-duration','1']
        # Import is only on the first launch; the same parent parameter is kept
        # on resume for exact configuration and provenance comparison.
        state.update(status='running',current_level=level,command=command);write_json(state_path,state)
        with (root/'output'/f'{tag}_L{level}.log').open('w') as log:
            proc=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            state['pid']=proc.pid;write_json(state_path,state);code=proc.wait()
        state['levels'].append(dict(level=level,returncode=code));write_json(state_path,state)
        if code:raise RuntimeError(f'L{level} exited with code {code}')
        m=json.loads((out/'run.json').read_text())
        if not m['levels'][level]['completed']:raise RuntimeError('Incomplete level')
        state.update(status='auditing_and_rendering');write_json(state_path,state)
        with (out/f'postprocess_L{level}.log').open('w') as log:
            subprocess.run([sys.executable,str(root/'scripts/cipc_report_needles.py'),str(out),'--film'],
                cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.loads((out/('audit.json' if level==2 else 'audit_prefix.json')).read_text())
        if not report['passed']:raise RuntimeError('Audit failed')
        if options.contact_audit:
            state.update(status='auditing_contact');write_json(state_path,state)
            with (out/f'contact_audit_L{level}.log').open('w') as log:
                subprocess.run([sys.executable,str(root/'scripts/cipc_audit_needle_clearance.py'),str(out),
                    '--level',str(level),'--linear-ccd'],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        state['levels'][-1]['audited']=True;write_json(state_path,state)
    state.update(status='completed',finished_unix=time.time());write_json(state_path,state)
except BaseException as exc:
    state.update(status='failed',error=repr(exc));write_json(state_path,state)
    raise
