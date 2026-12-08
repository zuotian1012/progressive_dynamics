"""Join audited, accepted L0 checkpoint segments for a mixed-step presentation.

The segment directories retain authoritative native logs. This output is a
presentation trajectory, not a claim that the run used a single time step.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--end',type=float,default=6.)
    p.add_argument('segments',type=Path,nargs='+')
    a=p.parse_args();chunks=[];times=[];sources=[];audits=[];metrics=[];previous=None
    for root in a.segments:
        root=root.resolve();m=json.loads((root/'run.json').read_text());r=m['levels'][0]
        audit=json.loads((root/'audit.json').read_text());n=r['completed_steps']
        assert n>0 and len(r['steps'])==n and audit['saved_states']==n+1
        assert audit['positions_sha256']==digest(root/'L0/positions.npy')
        assert not audit['intersecting_frames'] and audit['all_actual_residual_histories_pass']
        assert audit['max_principal_stretch']<m['material']['strain_limit'] and audit['min_triangle_area_m2']>1e-14
        assert audit['max_boundary_error_m']<=1e-12
        assert m['moving_dbc']=='feasible_exact_endpoint_then_constrained_newton'
        x=np.load(root/'L0/positions.npy',mmap_mode='r')[:n+1]
        t=m['parameters'].get('time_offset',0)+np.arange(n+1)*m['parameters']['dt']
        if previous is None:
            base=m;first=root;start=0
        else:
            assert np.isclose(t[0],times[-1][-1],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(chunks[-1][-1],x[0])
            assert m['checkpoint']['positions_sha256']==sources[-1]['positions_sha256']
            assert m['checkpoint']['step']==sources[-1]['accepted_steps']
            for key in ('mesh_0.npz','mesh_1.npz','mesh_2.npz','map_0_1.npz','map_1_2.npz'):
                with np.load(first/'assets'/key) as left,np.load(root/'assets'/key) as right:
                    assert left.files==right.files
                    for name in left.files:np.testing.assert_array_equal(left[name],right[name])
            assert {k:v for k,v in m['material'].items() if k!='dt'}=={k:v for k,v in base['material'].items() if k!='dt'}
            start=1
        chunks.append(x[start:].copy());times.append(t[start:]);audits.append(audit)
        with np.load(root/'metrics.npz') as values:
            metrics.append({key:values[key][start:].copy() for key in ('stretch','boundary_error','min_area')})
        sources.append(dict(path=str(root),accepted_steps=n,start_time=float(t[0]),end_time=float(t[-1]),
            dt=m['parameters']['dt'],binary_sha256=m['binary_sha256'],positions_sha256=audit['positions_sha256'],
            run_sha256=digest(root/'run.json'),audit_sha256=digest(root/'audit.json')))
        previous=m
    t=np.concatenate(times);assert abs(t[0])<1e-12 and abs(t[-1]-a.end)<1e-12
    assert np.all(np.diff(t)>0)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'L0').mkdir()
    shutil.copytree(first/'assets',out/'assets');np.save(out/'L0/positions.npy',np.concatenate(chunks));np.save(out/'times.npy',t)
    schedule=[]
    for source in sources:
        if schedule and schedule[-1]['dt']==source['dt']:schedule[-1]['end']=source['end_time']
        else:schedule.append(dict(start=source['start_time'],end=source['end_time'],dt=source['dt']))
    params={key:value for key,value in base['parameters'].items() if key not in ('source','build','resume_from','resume_step','resume_strain_stiffness')}
    params.update(steps=len(t)-1,dt=None,dt_schedule=schedule,dt_label=' → '.join(f'{q["dt"]:g}' for q in schedule),requested_end_time=a.end)
    material={key:value for key,value in base['material'].items() if key!='dt'}
    combined=dict(completed=True,status='completed',scene='twist',moving_dbc=base['moving_dbc'],parameters=params,
        material=material,levels=[dict(level=0,completed=True,completed_steps=len(t)-1)],segments=sources,
        scope='Presentation assembly of accepted, audited checkpoint segments. Native logs remain in segment directories; mixed time step and boundary continuation revisions.')
    result=dict(completed=True,passed=True,saved_states=len(t),end_time=float(t[-1]),intersecting_frames=[],
        max_principal_stretch=max(q['max_principal_stretch'] for q in audits),
        max_boundary_error_m=max(q['max_boundary_error_m'] for q in audits),
        min_triangle_area_m2=min(q['min_triangle_area_m2'] for q in audits),
        maximum_contacts=max(q['maximum_contacts'] for q in audits),maximum_newton=max(q['maximum_newton'] for q in audits),
        all_actual_residual_histories_pass=True,positions_sha256=digest(out/'L0/positions.npy'),
        times_sha256=digest(out/'times.npy'),segments=sources,
        scope='All accepted saved states checked by segment audits; exact shared endpoints verified. Static self intersection only, not independent continuous CCD certification. L0 only.')
    np.savez(out/'metrics.npz',**{key:np.concatenate([q[key] for q in metrics]) for key in metrics[0]})
    for name,value in [('run.json',combined),('audit.json',result)]:
        (out/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
