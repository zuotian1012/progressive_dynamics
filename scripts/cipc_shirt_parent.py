"""Validate the completed parent of a no-gripper C-IPC VelPro shirt run."""
import hashlib
import json
import numpy as np
from scipy.sparse import load_npz
from progressive.prolongation import ShellProlongation


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def velpro_prediction(current,parent,U,step,dt):
    """step is the one-based destination frame. The first velocity is zero.

    PD++ Eq. (5): current fine position plus h U v_parent at time step-1.
    No parent future frame, nonlinear offset, or child velocity is injected.
    Gravity is added exactly once by the native C-IPC hook.
    """
    if step<1 or step>len(parent)-1 or dt<=0:raise ValueError('Invalid VelPro time index')
    return current.copy() if step==1 else current+U@(parent[step-1]-parent[step-2])


def load_parent(root,inputs,assets,manifest,a):
    root=root.resolve()
    level=getattr(a,'level',2);coarse=level-1
    if level not in (2,3):raise ValueError('Require child level 2 or 3')
    meta=json.loads((root/'run.json').read_text())
    if (meta.get('level')!=coarse or not meta.get('completed') or meta.get('status')!='completed'
            or meta.get('completed_steps',0)<a.steps or meta.get('elastic_model')!='psq'):
        raise ValueError(f'Require a completed PSQ L{coarse} parent covering the requested window')
    old=meta['input_manifest']
    if meta.get('scene')!='freefall_ground' or manifest.get('scene')!='freefall_ground':
        raise ValueError('Parent replay currently supports the no-gripper drop only')
    for m in (old,manifest):
        if m['objects'] or m['cloth_pins'] or m['initial_velocity']!=[0,0,0]:
            raise ValueError('Require zero initial velocity, no robots and no cloth pins')
    if meta['dt']!=a.dt or old['initial_translation']!=manifest['initial_translation']:
        raise ValueError('Parent/child time step or common translation mismatch')
    for key in ('young','density','poisson','thickness','strain_limit','strain_activation',
                'contact_distance','friction','gravity','tolerance'):
        if meta['parameters'][key]!=getattr(a,key):raise ValueError(f'Parent/child parameter mismatch: {key}')
    for name in (f'cloth_{coarse}.obj','cloth_3.obj','table.obj','table.npz','targets.npy'):
        if old['files_sha256'][name]!=sha(inputs/name):raise ValueError(f'Parent input mismatch: {name}')
    for name,digest in old['source_hashes'].items():
        basename=name.replace('\\','/').split('/')[-1]
        if basename.endswith(('.npz','.npy')) and sha(assets/basename)!=digest:
            raise ValueError(f'Parent hierarchy changed: {basename}')
    x=np.load(root/'positions.npy',mmap_mode='r')
    mesh=np.load(assets/f'mesh_{coarse}.npz');child=np.load(assets/f'mesh_{level}.npz')
    if x.shape!=(meta['steps']+1,len(mesh['vertices']),3) or not np.isfinite(x).all():
        raise ValueError('Invalid parent trajectory shape or nonfinite state')
    if not np.array_equal(np.load(root/'faces.npy'),mesh['faces']):raise ValueError('Parent topology mismatch')
    shift=np.array(manifest['initial_translation'])
    if not np.array_equal(x[0],mesh['vertices']+shift):raise ValueError('Parent initial state mismatch')
    p=ShellProlongation(mesh['vertices'],child['vertices'],mesh['faces'],load_npz(assets/f'map_{coarse}_{level}.npz'),
                        np.load(assets/f'anchors_{coarse}_{level}.npy'))
    rest_error=float(np.max(np.abs(p.position(x[0])-(child['vertices']+shift))))
    if rest_error>1e-10:raise ValueError('Parent-to-child initial prolongation mismatch')
    records=[json.loads(line) for line in (root/'steps.jsonl').read_text().splitlines()]
    if len(records)!=meta['steps'] or [s['step'] for s in records]!=list(range(1,len(records)+1)):
        raise ValueError('Parent step log incomplete')
    previews=[]
    for s in records:
        if s.get('preview_stop'):
            info=s['preview_info']
            if (s['converged'] or not info['stopped'] or not info['restored_pre_search_position']
                    or not 0<=info['alpha']<info['gamma']<info['feasible_alpha']):
                raise ValueError('Invalid parent preview acceptance')
            previews.append(s['step'])
        elif not s['converged']:raise ValueError('Parent step was not accepted')
    return x,dict(path=str(root),level=coarse,completed_steps=meta['completed_steps'],ancestor=meta.get('parent'),
        preview_stopped_steps=previews,initial_prolongation_max_error_m=rest_error,
        binary_sha256=meta['binary_sha256'],
        files_sha256={name:sha(root/name) for name in ('run.json','positions.npy','steps.jsonl','faces.npy')},
        transfer_sha256=sha(assets/f'map_{coarse}_{level}.npz'),
        scope='Sequential VelPro velocity prediction; no extra consistency potential or vertical refinement')
