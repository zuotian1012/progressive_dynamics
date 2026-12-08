"""Run enlarged basin demos sequentially at mu=0, 0.3 and 1.0 in WSL."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from atomic_json import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runner = root / 'scripts/cipc_run_paper_demos.py'
    sources = [runner, root / 'scripts/cipc_pd.py', root / 'scripts/cipc_run_pd.py',
               root / 'progressive/integrators.py']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    state = dict(status='running', completed=False, order=[0.0, 0.3, 1.0],
                 sources_sha256=hashes, runs=[])
    write_json(out / 'suite.json', state)
    try:
        for tag, mu in [('mu0', 0.0), ('mu03', 0.3), ('mu10', 1.0)]:
            for path, digest in hashes.items():
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f'Simulation source changed: {path}')
            run = out / tag
            command = [sys.executable, str(runner), '--scene', 'basin', '--output', str(run),
                       '--base', '32', '--steps', '150', '--dt', '.02',
                       '--friction', str(mu), '--threads', '4']
            row = dict(tag=tag, friction=mu, status='running', command=command)
            state['runs'].append(row)
            write_json(out / 'suite.json', state)
            print(f'Starting {tag}: 3 levels, 150 steps each', flush=True)
            start = time.perf_counter()
            with (out / f'{tag}.log').open('w') as log:
                process = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            row.update(returncode=process.returncode, elapsed_seconds=time.perf_counter()-start)
            if process.returncode:
                row['status'] = 'failed'
                raise RuntimeError(f'{tag} failed; see {tag}.log')
            metadata = json.loads((run / 'run.json').read_text())
            if not metadata['completed'] or len(metadata['levels']) != 3 or any(
                    not r['completed'] or r['completed_steps'] != 150 for r in metadata['levels']):
                raise RuntimeError(f'{tag} did not complete all three levels')
            row['status'] = 'completed'
            write_json(out / 'suite.json', state)
            print(f'Completed {tag} in {row["elapsed_seconds"]:.1f}s', flush=True)
        state.update(status='completed', completed=True)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc))
        raise
    finally:
        write_json(out / 'suite.json', state)


if __name__ == '__main__':
    main()
