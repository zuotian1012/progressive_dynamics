"""Own the WSL child process, record its exit, and postprocess both plate levels."""
import json
from pathlib import Path
import subprocess
import sys
import time
from atomic_json import write_json

root = Path(__file__).resolve().parents[1]
tag = 'cipc_vertical_plate_velpro_L12_tol1e-3_20261205'
out = root / 'output' / tag
status_path = root / 'output' / f'{tag}_supervisor.json'
state = dict(status='initializing', started_unix=time.time(), run=str(out))
write_json(status_path, state)
try:
    if out.exists():
        raise FileExistsError(out)
    command = ['wsl', '-d', 'Ubuntu-22.04', '--cd',
               '/mnt/c/Users/zuotian/Desktop/zengruotian/progressive_dynamics',
               '--exec', 'python3', 'scripts/cipc_run_vertical_plate_chain.py',
               '--parent', 'output/cipc_vertical_plate_L0_20261204',
               '--output', f'output/{tag}', '--tolerance', '0.001']
    state.update(status='running', command=command)
    with (root / 'output' / f'{tag}.log').open('w') as log:
        process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        state['wsl_launcher_pid'] = process.pid
        while process.poll() is None:
            state['heartbeat_unix'] = time.time()
            try:
                meta = json.loads((out / 'run.json').read_text())
                state['current_level'] = meta.get('current_level')
                state['accepted_steps'] = {str(r['level']): r['completed_steps'] for r in meta['levels']}
            except (FileNotFoundError, json.JSONDecodeError, PermissionError):
                pass
            write_json(status_path, state)
            time.sleep(10)
    state.update(returncode=process.returncode, process_exited_unix=time.time())
    meta = json.loads((out / 'run.json').read_text())
    complete = process.returncode == 0 and meta.get('completed', False)
    state.update(status='postprocessing' if complete else 'interrupted_or_failed',
                 simulation_completed=complete)
    write_json(status_path, state)
    for level in (1, 2):
        record = next((r for r in meta['levels'] if r['level'] == level), None)
        if record is None or record['completed_steps'] == 0:
            continue
        with (out / f'postprocess_L{level}.log').open('w') as log:
            cmd = [sys.executable, str(root / 'scripts/cipc_report_vertical_plate.py'),
                   str(out), '--level', str(level), '--ccd']
            if complete:
                cmd.append('--film')
            result = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            if (out / f'audit_L{level}.json').exists():
                subprocess.run([sys.executable, str(root / 'scripts/cipc_check_plate_interpolation.py'),
                                str(out), '--level', str(level)], cwd=root,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            result.check_returncode()
    if not complete:
        raise RuntimeError(f'Simulation exited before completion: returncode={process.returncode}, status={meta.get("status")}')
    state.update(status='completed', finished_unix=time.time())
    write_json(status_path, state)
except BaseException as exc:
    state.update(status='failed', error=repr(exc), finished_unix=time.time())
    write_json(status_path, state)
    raise
