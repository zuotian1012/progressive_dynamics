"""PSQ transfer around native C-IPC fine-shell derivatives; no Python solver."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, load_npz
from progressive.prolongation import Hierarchy


def load_hierarchy(assets, levels):
    assets = Path(assets)
    if levels < 1:
        raise ValueError('At least one level required')
    rests, faces, maps = [], [], []
    for k in range(levels):
        with np.load(assets/f'mesh_{k}.npz') as m:
            rests.append(m['vertices']); faces.append(m['faces'])
        if k:
            maps.append(load_npz(assets/f'map_{k-1}_{k}.npz'))
    def anchor(i, j):
        path = assets/f'anchors_{i}_{j}.npy'
        return np.load(path) if path.exists() else None
    return Hierarchy(rests, faces, maps,
                     [anchor(k,k+1) for k in range(levels-1)],
                     [anchor(k,levels-1) for k in range(levels)])


class NativeProxy:
    """Frozen-offset gradient U^T g and full P(x) trial energy.

    Order 2 remains available ONLY for derivative diagnostics/negative controls.
    Bridge v2 never requests it: the solve uses current-level native Hessians.

    The native evaluator already includes h^2. Never scale a second time.
    SPD projection happens on native fine elements before restriction.
    """
    def __init__(self, transfer, evaluate):
        self.transfer = transfer
        self.evaluate = evaluate
        self.calls = [0, 0, 0]

    def __call__(self, x, h, order, project_spd):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.transfer.U.shape[1], 3) or not np.isfinite(x).all():
            raise ValueError('Invalid coarse proxy state')
        if not np.isfinite(h) or h <= 0 or order not in (0,1,2):
            raise ValueError('Invalid derivative request')
        self.calls[order] += 1
        try:
            y = self.transfer.position(x)
        except (ValueError, np.linalg.LinAlgError):
            if order == 0:
                return float('inf')
            raise
        result = self.evaluate(y, h, order, project_spd)
        if order == 0:
            return float(result)
        if order == 1:
            return np.ascontiguousarray(self.transfer.U.T @ np.asarray(result))
        row, col, values = result
        n = 3*len(y)
        fine = coo_matrix((values,(row,col)), shape=(n,n)).tocsr()
        coarse = (self.transfer.U3.T @ fine @ self.transfer.U3).tocoo()
        return (np.asarray(coarse.row, dtype=np.int32), np.asarray(coarse.col, dtype=np.int32),
                np.asarray(coarse.data, dtype=np.float64))


def residual_diagnostics(path, offset, tolerance):
    """Record actual Newton logs without imposing an additional stopping rule.

    Successful native return (and no Terminate flag) decides acceptance.
    In particular, the native tiny-line-search branch need not produce three
    actual log entries below tolerance. Missing/malformed logs are diagnostic.
    """
    try:
        with Path(path).open() as stream:
            stream.seek(offset)
            rows = [[float(v) for v in line.split()] for line in stream if line.strip()]
    except (OSError, ValueError) as exc:
        return dict(last_three_residuals=[],residual_log_error=str(exc),
                    three_actual_residuals_below_tolerance=False)
    raw = [row[-1] for row in rows[-3:]]
    values = [v if np.isfinite(v) else None for v in raw]
    return dict(last_three_residuals=values, residual_log_rows=len(rows),
                final_actual_residual=values[-1] if values else None,
                three_actual_residuals_below_tolerance=bool(len(raw)==3 and
                    all(np.isfinite(v) and 0<=v<=tolerance for v in raw)))
