"""Wait for a plate run to finish, then audit and render its accepted trajectory."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--level', type=int, default=1)
    a = p.parse_args()
    run = a.run.resolve()
    scripts = Path(__file__).resolve().parent
    state_path = run / f'finalization_L{a.level}.json'
    state = dict(status='waiting', level=a.level)

    def save():
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        temp = state_path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(state_path)

    def execute(script, *args):
        subprocess.run([sys.executable, str(scripts / script), str(run),
                        '--level', str(a.level), *args], check=True)

    save()
    try:
        while True:
            try:
                meta = json.loads((run / 'run.json').read_text())
            except (json.JSONDecodeError, PermissionError):
                time.sleep(2)
                continue
            if meta.get('status') in ('completed', 'failed'):
                break
            time.sleep(30)
        record = next(r for r in meta['levels'] if r['level'] == a.level)
        state.update(status='auditing', simulation_status=meta['status'],
                     accepted_steps=record['completed_steps'],
                     simulation_error=meta.get('error'))
        save()
        # A failed run is audited as an accepted prefix, never labeled complete.
        report_error = None
        try:
            execute('cipc_report_vertical_plate.py', '--ccd',
                    *(['--film'] if meta['completed'] else []))
        except subprocess.CalledProcessError as exc:
            report_error = exc
        execute('cipc_check_plate_interpolation.py')
        audit_path = run / f'audit_L{a.level}.json'
        if report_error is not None:
            raise report_error
        state.update(status='completed', audit=str(audit_path),
                     simulation_completed=bool(meta['completed']))
        save()
    except BaseException as exc:
        state.update(status='failed', error=repr(exc))
        save()
        raise


if __name__ == '__main__':
    main()
