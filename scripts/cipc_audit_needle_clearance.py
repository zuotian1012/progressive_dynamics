"""Audit needle clearance and optional linear paths between saved CIPC states.

The reconstructed frame-to-frame paths are not the native Newton update paths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import ipctk
import numpy as np
from atomic_json import write_json


def audit(run, linear_ccd=False, allow_prefix=False, level_index=0, log_path=None):
    meta = json.loads((run/'run.json').read_text())
    level = next(r for r in meta['levels'] if r['level'] == level_index)
    level_dir = run/f'L{level_index}'
    if not level['completed'] and not allow_prefix:
        raise ValueError('Completed level required; --allow-prefix is diagnostic only')
    count = level['completed_steps']
    cloth = np.load(run/f'assets/mesh_{level_index}.npz')
    obstacle = np.load(run/'assets/obstacle.npz')
    n = len(cloth['vertices'])
    f = np.vstack((cloth['faces'], obstacle['faces']+n)).astype(np.int32)
    e = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    rest = np.vstack((cloth['vertices'], obstacle['vertices']))
    mesh = ipctk.CollisionMesh(rest, e, f)
    # Native filters avoid Python callbacks inside the broad phase.
    mesh.can_collide = ipctk.make_vertex_patches_filter(
        np.r_[np.zeros(n, dtype=np.int32), np.ones(len(obstacle['vertices']), dtype=np.int32)])
    moving_mesh = ipctk.CollisionMesh(rest, e, f)
    moving_mesh.can_collide = ipctk.make_static_obstacle_filter(n)
    x = np.load(level_dir/'positions.npy', mmap_mode='r')
    ox = np.load(level_dir/'obstacle_positions.npy', mmap_mode='r')
    xi = meta['material']['thickness']
    cutoff = xi + meta['material']['contact_distance']
    ipctk.set_num_threads(2)
    rows = []
    previous = None
    for i in range(count+1):
        world = np.vstack((x[i], ox[i]))
        if not np.isfinite(world).all():
            raise ValueError(f'Nonfinite state {i}')
        contacts = ipctk.NormalCollisions()
        contacts.build(mesh, world, cutoff)
        # IPC Toolkit returns squared distance (verified on parallel triangles).
        d2 = float(contacts.compute_minimum_distance(mesh, world))
        distance = float(np.sqrt(d2)) if np.isfinite(d2) else None
        row = dict(step=i, time=i*meta['parameters']['dt'],
                   needle_distance_m=distance,
                   needle_distance_lower_bound_m=cutoff if distance is None else distance,
                   thickness_margin_m=None if distance is None else distance-xi,
                   saved_state_intersection=bool(ipctk.has_intersections(moving_mesh, world)))
        if linear_ccd and previous is not None:
            # Zero geometric distance tests actual crossing, not contact skin.
            row['linear_path_safe_fraction'] = float(ipctk.compute_collision_free_stepsize(
                moving_mesh, previous, world, min_distance=0.0))
        rows.append(row)
        previous = world
        if i % 50 == 0:
            print(f'Clearance audit {i}/{count}', flush=True)
    if log_path is None:
        suffix = '' if level_index == 0 else f'_L{level_index}'
        log_path = run.parent/(run.name+suffix+'.log')
    log = log_path.read_bytes().decode('utf-8', errors='replace')
    alphas = [float(s) for s in re.findall(r'intersection free step size = ([\deE+.-]+)', log)]
    stiffness = [float(s) for s in re.findall(r'kappa = ([\deE+.-]+)', log)]
    finite = [r for r in rows if r['needle_distance_m'] is not None]
    minimum = min(finite, key=lambda r: r['needle_distance_m']) if finite else None
    steps = level['steps'][:count]
    converged = all(s['converged'] and not s['preview_stop'] and
                    s['three_actual_residuals_below_tolerance'] for s in steps)
    failed_states = [r['step'] for r in rows if r['saved_state_intersection']]
    failed_linear = [r['step'] for r in rows if r.get('linear_path_safe_fraction', 1.) < 1.]
    result = dict(level=level_index, vertices=n, completed=level['completed'], completed_steps=count,
                  minimum_needle_distance=minimum, contact_thickness_m=xi,
                  all_native_steps_converged=converged,
                  saved_state_intersections=failed_states,
                  saved_state_clearance_passed=not failed_states and
                      (minimum is None or minimum['needle_distance_m'] > xi),
                  linear_ccd_checked=linear_ccd,
                  linear_path_flagged_steps=failed_linear,
                  native_ccd_calls=len(alphas),
                  native_ccd_limited_calls=sum(a < 1. for a in alphas),
                  minimum_native_ccd_fraction=min(alphas, default=None),
                  native_kappa_values=sorted(set(stiffness)),
                  positions_sha256=hashlib.sha256((level_dir/'positions.npy').read_bytes()).hexdigest()
                      if level['completed'] else None,
                  scope='Saved-state cloth/self/needle intersections and cloth-needle clearance. '
                        'Optional CCD checks straight interpolation between saved frames, '
                        'not the actual native Newton paths. Native CCD statistics are logs, '
                        'not an independent certification. A flagged interpolation is not '
                        'proof of native-path penetration.', rows=rows)
    name = 'sharp_contact_audit.json' if level['completed'] else 'sharp_contact_audit_prefix.json'
    write_json((run if level_index == 0 else level_dir)/name, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--linear-ccd', action='store_true')
    p.add_argument('--allow-prefix', action='store_true')
    p.add_argument('--level', type=int, choices=range(3), default=0)
    p.add_argument('--log', type=Path)
    args = p.parse_args()
    result = audit(args.run, args.linear_ccd, args.allow_prefix, args.level, args.log)
    if not result['saved_state_clearance_passed'] or not result['all_native_steps_converged']:
        raise SystemExit(1)
