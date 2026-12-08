"""Compact read-only status for a running ring experiment."""
import json
import re
import sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]);m=json.loads((root/'run.json').read_text());r=m['levels'][-1]
k=r['level'];i=r['completed_steps'];x=np.load(root/f'L{k}/positions.npy',mmap_mode='r')
status=dict(status=m['status'],level=k,step=i,attempt=r.get('attempting_step'),
    below=int(np.sum(x[i,:,2]<-.016)),vertices=r['vertices'],
    last_iterations=r['steps'][-1]['newton_iterations'] if r['steps'] else None,
    wall=round(m.get('continuation_wall_seconds',m.get('wall_seconds',0))),error=m.get('error'))
log=Path(str(root)+'.log')
if log.exists():
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-32768))
        tail=stream.read().decode(errors='replace')
    iterations=re.findall(r'PNIter(\d+): Newton res = ([\deE+.\-]+)',tail)
    if iterations:status['native_iteration'],status['native_residual']=iterations[-1]
print(json.dumps(status))
