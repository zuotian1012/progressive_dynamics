"""Create a verified, isolated C-IPC checkout with the PD CPU reference bridge."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected pinned upstream source: {old[:100]!r}')
    return text.replace(old, new, 1)


def prepare(destination):
    destination = destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {destination}')
    manifest = json.loads((ROOT/'native/cipc/source_manifest.json').read_text())
    source = ROOT/'external/Codim-IPC-main'
    # Verify everything before creating the derived tree.
    for name, digest in manifest['verified_source_files'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Upstream source changed: {name}')
    for name in manifest['verified_source_files']:
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source/name, target)
    path = destination/'Library/FEM/Shell/INC_POTENTIAL.h'
    s = path.read_text()
    s = once(s, '#include <FEM/Shell/STITCH.h>', '#include <FEM/Shell/STITCH.h>\n#include <FEM/Shell/pd_hooks.h>')
    for suffix, args, replacement in [
        ('Energy', 'value', 'value += PD_Energy(X, staticSolve ? T(1) : h);'),
        ('Gradient', '', 'PD_Gradient(X, staticSolve ? T(1) : h, nodeAttr);')]:
        extra = 'projectSPD, ' if suffix == 'Hessian' else ''
        tail = ', '+args if args else ''
        call = f'Compute_Membrane_{suffix}(Elem, staticSolve ? 1.0 : h, {extra}DBCb, X, nodeAttr, elemAttr, elasticityAttr{tail});'
        s = once(s, call, f'if (PD_Has(X)) {{ {replacement} }}\n            else {{ {call} }}')
    if s.count('if (bendingStiffMult) {') != 3:
        raise ValueError('Unexpected bending branches')
    # Only energy/gradient use the finest proxy (which already includes bending).
    # PSQ 4.5 uses the CURRENT mesh projected Hessian, including native bending.
    # The Hessian function follows energy and gradient in the pinned source.
    s = s.replace('if (bendingStiffMult) {', 'if (bendingStiffMult && !PD_Has(X)) {', 2)
    path.write_text(s)
    path = destination/'Library/FEM/Shell/IMPLICIT_EULER.h'
    s = path.read_text()
    s = once(s, '        std::cout << "Xn and Xtilde prepared"', '        PD_Predict(X, Xtilde, h, a);\n        std::cout << "Xn and Xtilde prepared"')
    s = once(s, '    do {\n        // Check_Membrane_Gradient', '    do {\n        PD_Check_Budget(X, PNIter);\n        // Check_Membrane_Gradient')
    s = once(s, '        T alpha, feasibleAlpha;',
             '        PD_Diagnostic_Direction(X, sol, rhs, sysMtr, PNIter, useGD);\n        T alpha, feasibleAlpha;')
    s = once(s, '        alpha /= 2.0;\n        printf("E %le',
             '        PD_Diagnostic_Energy(X, E, valid, alpha);\n        alpha /= 2.0;\n        printf("E %le')
    s = once(s, '    Eprev = E;\n}', '''    if (PD_Try_Preview_Stop(X, alpha * 2, feasibleAlpha, sol,
            staticSolve ? T(1) : h, NewtonTol, int(X.size - DBC.size), DBCStiff, Eprev, E)) {
        // PSQ Algorithm 1: exit BEFORE x += alpha*d for a tiny coarse search.
        // Keep the feasible pre-search iterate; finalize native velocity normally.
        Xprev.deep_copy_to(X);
        if (withCollision) {
            Compute_Constraint_Set<T, dim, false, elasticIPC>(X, nodeAttr, boundaryNode, boundaryEdge, boundaryTri,
                particle, rod, NNExclusion, BNArea, BEArea, BTArea, codimBNStartInd, DBCb, dHat2, thickness, false, constraintSet, constraintSetPTEE, stencilInfo);
        }
        return;
    }
    Eprev = E;
}''')
    s = once(s, '        resRecord.push_back(L2Norm);',
             '        if (PD_Preview_Stopped(X)) break; // labelled coarse preview, not convergence\n        resRecord.push_back(L2Norm);')
    path.write_text(s)
    path = destination/'Library/EXPORTER.cpp'
    path.write_text(once(path.read_text(), '    Export_FEM(FEM_m);', '    Export_FEM(FEM_m);\n    Export_PD(m);'))
    shutil.copy2(ROOT/'native/cipc/pd_hooks.h', destination/'Library/FEM/Shell/pd_hooks.h')
    changed = ['Library/FEM/Shell/INC_POTENTIAL.h', 'Library/FEM/Shell/IMPLICIT_EULER.h',
               'Library/EXPORTER.cpp', 'Library/FEM/Shell/pd_hooks.h']
    manifest.update(variant='pd-cpu-current-hessian-v2', solver_source_changes=changed,
                    elastic_hessian='current_level_native_projected',
                    strict_actual_residual_history=False,
                    derived_sha256={name: hashlib.sha256((destination/name).read_bytes()).hexdigest() for name in changed})
    (destination/'pd_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def refresh_hook(destination):
    """Refresh only our header, refusing any unrecorded changes to the checkout."""
    manifest = json.loads((destination/'pd_manifest.json').read_text())
    for name, digest in {**manifest['verified_source_files'], **manifest['derived_sha256']}.items():
        if hashlib.sha256((destination/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Derived source has unrecorded edits: {name}')
    name = 'Library/FEM/Shell/pd_hooks.h'
    shutil.copy2(ROOT/'native/cipc/pd_hooks.h', destination/name)
    manifest['derived_sha256'][name] = hashlib.sha256((destination/name).read_bytes()).hexdigest()
    (destination/'pd_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--refresh-hook', action='store_true')
    a = p.parse_args()
    result = refresh_hook(a.destination) if a.refresh_hook else prepare(a.destination)
    print(json.dumps({'variant': result['variant'], 'changed': result['solver_source_changes']}, indent=2))
