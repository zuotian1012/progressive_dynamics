"""Audit every CIPC control layer and match independent step files to final arrays."""
import argparse
import json
from pathlib import Path
import numpy as np
from cipc_report_vertical_plate import Scene,audit
from cipc_run_plate_friction_control import digest


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve()
    meta=json.loads((run/'run.json').read_text());assert meta['completed']
    results=[]
    for k in range(3):
        scene=Scene(run,k);result=audit(scene,False);assert result['saved_state_passed']
        if meta['material'].get('no_contact',False):
            assert scene.record['with_collision'] is False
            assert all(row['with_collision'] is False for row in scene.record['steps'])
            assert result['maximum_contacts']==0
        for row in scene.record['steps']:
            step=row['step'];path=run/f'L{k}/frames/{step:04d}.npy'
            assert digest(path)==row['frame_sha256']
            frame=np.load(path);np.testing.assert_array_equal(frame[:len(scene.rest)],scene.x[step])
            np.testing.assert_array_equal(frame[len(scene.rest):],scene.ox[step])
        results.append(result)
    report=dict(passed=True,friction=meta['material']['friction'],per_frame_hash_and_exact_array_readback=True,levels=results)
    (run/'control_audit.json').write_text(json.dumps(report,indent=2));print('CONTROL AUDIT PASSED',flush=True)


if __name__=='__main__':main()
