"""Finish the already-running needle experiment with an audit and movie."""
import json
from pathlib import Path
import subprocess
import sys
import time
from atomic_json import write_json

run=Path(sys.argv[1]).resolve()
root=Path(__file__).resolve().parents[1]
state=run/'postprocess.json'
write_json(state,dict(status='waiting_for_simulation'))
try:
    while True:
        m=json.loads((run/'run.json').read_text())
        if m['status'] in ('coarse_ready','completed','failed'):break
        time.sleep(10)
    command=[sys.executable,str(root/'scripts/cipc_report_needles.py'),str(run)]
    if m['status']!='failed':command.append('--film')
    write_json(state,dict(status='auditing_and_rendering',simulation_status=m['status']))
    subprocess.run(command,cwd=root,check=True)
    write_json(state,dict(status='completed',simulation_status=m['status'],film=m['status']!='failed'))
except BaseException as exc:
    write_json(state,dict(status='failed',error=repr(exc)))
    raise
