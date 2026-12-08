"""Lossless OBJ export of one hierarchy level for native C-IPC Direct runs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def export(assets, output, level=7):
    if level < 0:
        raise ValueError('Level must be nonnegative')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    # Validate both meshes before creating output, including degenerate triangles.
    meshes = []
    for source, name in [(f'mesh_{level}.npz', 'cloth'), ('bunny.npz', 'bunny')]:
        path = assets/source
        with np.load(path, allow_pickle=False) as data:
            x, f = data['vertices'], data['faces']
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 3 or not np.isfinite(x).all():
            raise ValueError(f'Invalid vertices: {source}')
        if (f.ndim != 2 or f.shape[1] != 3 or not len(f)
                or not np.issubdtype(f.dtype, np.integer) or f.min() < 0 or f.max() >= len(x)):
            raise ValueError(f'Invalid faces: {source}')
        tri = x[f]
        if np.any(np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1) <= 1e-16):
            raise ValueError(f'Degenerate triangles: {source}')
        meshes.append((source, name, path, x, f))
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'source': str(assets.resolve()), 'level': level, 'meshes': {},
                'coordinate_transform': 'identity; Z up', 'method': 'direct',
                'elastic_model': 'native current-level shell; no PSQ proxy', 'ground': False}
    for source, name, path, x, f in meshes:
        dest = output/(name+'.obj')
        with dest.open('w', newline='\n') as stream:
            np.savetxt(stream, x, fmt='v %.17g %.17g %.17g')
            np.savetxt(stream, f+1, fmt='f %d %d %d')
        manifest['meshes'][name] = {'source_file': source, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'obj_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(), 'vertices': len(x), 'faces': len(f),
            'bounds': [x.min(axis=0).tolist(), x.max(axis=0).tolist()]}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return manifest

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, default=Path('output/bunny_paper_assets'))
    p.add_argument('--output', type=Path, default=Path('output/cipc_bunny_inputs'))
    p.add_argument('--level', type=int, default=7)
    a = p.parse_args()
    export(a.assets, a.output, a.level)
