"""Windows supervisor: native WSL coarse solve, movie, remaining levels, sync movie."""
import argparse,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
from atomic_json import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name',required=True)
    p.add_argument('--prepared-name',required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    if Path(a.run_name).name!=a.run_name or Path(a.prepared_name).name!=a.prepared_name:
        p.error('Pass directory names within output')
    launch=root/'output'/(a.run_name+'_launch');launch.mkdir(parents=True,exist_ok=True)
    run=root/'output'/a.run_name
    state=dict(status='running',run=str(run),started_at=datetime.now(timezone.utc).isoformat(),stages=[])
    state_path=launch/'pipeline.json';write_json(state_path,state)
    wslroot='/mnt/'+root.drive[0].lower()+root.as_posix()[2:]
    base=['wsl.exe','-d','Ubuntu-22.04','--cd',wslroot,'--','python3','-u','scripts/cipc_run_paper_demos.py',
          '--scene','basin','--output','output/'+a.run_name,'--prepared-assets','output/'+a.prepared_name,
          '--steps','150','--dt','.02','--friction','.3','--threads','4','--max-newton','1500','--tolerance','.001','--preview-gamma','1e-8']
    def execute(name,command):
        row=dict(name=name,status='running',command=command,started_at=datetime.now(timezone.utc).isoformat())
        state['stages'].append(row);state['current_stage']=name;write_json(state_path,state)
        with (launch/(name+'.stdout.log')).open('wb') as stdout,(launch/(name+'.stderr.log')).open('wb') as stderr:
            process=subprocess.Popen(command,cwd=root,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            row['pid']=process.pid;write_json(state_path,state);code=process.wait()
        row.update(returncode=code,status='completed' if code==0 else 'failed',finished_at=datetime.now(timezone.utc).isoformat())
        write_json(state_path,state)
        if code:raise RuntimeError(f'{name} exited with code {code}; see stage logs')
    try:
        execute('coarse',base+['--max-level','0'])
        execute('coarse_video',[sys.executable,str(root/'scripts/cipc_render_shirt_basin_coarse.py'),str(run)])
        execute('middle_fine',base+['--start-level','1','--max-level','2'])
        execute('sync_video',[sys.executable,str(root/'scripts/cipc_render_basin_levels_sync.py'),'--run',str(run),'--render-only','--shirt'])
        state.update(status='completed',finished_at=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:write_json(state_path,state)


if __name__=='__main__':main()
