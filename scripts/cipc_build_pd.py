"""Build the isolated PD native module and bind binary provenance to its source."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from cipc_prepare_pd import ROOT, prepare


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('/opt/cipc-pd-hessian-v2/source'))
    p.add_argument('--build',type=Path,default=Path('/opt/cipc-pd-hessian-v2/build'))
    p.add_argument('--deps',type=Path,default=Path('/opt/cipc-baseline/deps'))
    p.add_argument('--optimization',choices=['O1','O2','O3'],default='O1',help='Compiler optimization level; no fast-math')
    a=p.parse_args()
    source,build,deps=a.source.resolve(),a.build.resolve(),a.deps.resolve()
    if not source.exists():prepare(source)
    manifest=json.loads((source/'pd_manifest.json').read_text())
    if manifest.get('elastic_hessian')!='current_level_native_projected':
        raise ValueError('Create a fresh v2 source tree; refreshing the hook alone does not fix Hessian assembly')
    digests={**manifest['verified_source_files'],**manifest['derived_sha256']}
    for name,digest in digests.items():
        if sha(source/name)!=digest:raise ValueError(f'Unrecorded source modification: {name}')
    if sha(source/'Library/FEM/Shell/pd_hooks.h')!=sha(ROOT/'native/cipc/pd_hooks.h'):
        raise ValueError('Run cipc_prepare_pd.py --refresh-hook before rebuilding')
    build.mkdir(parents=True,exist_ok=True)
    commands=[['cmake','-S',str(ROOT/'native/cipc'),'-B',str(build),
               f'-DCIPC_SOURCE_ROOT={source}',f'-DCIPC_DEPS_ROOT={deps}',
               '-DCMAKE_BUILD_TYPE=Release',f'-DCMAKE_CXX_FLAGS_RELEASE=-{a.optimization} -DNDEBUG'],
              ['cmake','--build',str(build),'-j','1']]
    with (build/'pd_build.log').open('w') as log:
        for command in commands:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    binaries=list(build.glob('JGSL*.so'))
    if len(binaries)!=1:raise RuntimeError(f'Expected one JGSL module: {binaries}')
    for name,digest in digests.items():
        if sha(source/name)!=digest:raise RuntimeError(f'Source changed during build: {name}')
    provenance=dict(binary=str(binaries[0]),binary_sha256=sha(binaries[0]),
                    source_manifest_sha256=sha(source/'pd_manifest.json'),
                    cmake_sha256=sha(ROOT/'native/cipc/CMakeLists.txt'),commands=commands)
    (build/'pd_build.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps(provenance,indent=2))


if __name__=='__main__':main()
