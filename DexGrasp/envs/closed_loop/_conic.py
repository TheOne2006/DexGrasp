"""Full-size conic route for degenerate or unusually large contact patches."""
import clarabel as cb
import numpy as np

from .parameters import SCALE


def normal_response(obs, jac, palm):
    """Map du to point loads, summing to one calibrated change per loaded link."""
    # Unmodeled palm and <0.2 N links retain the measured force.
    ids, f = obs.bodies, obs.loads
    total = np.bincount(ids, weights=f)
    active = (total[ids] >= .2) & (ids != palm)
    share = np.zeros_like(f)
    share[active] = f[active] / total[ids[active]]
    rows = np.zeros((len(total), 28))
    np.add.at(rows, ids, jac[:, 0] * share[:, None])
    rows[:, :6] *= 150.
    rows[:, 6:] *= 330.
    return share[:, None] * rows[ids]


def _solver_settings():
    s = cb.DefaultSettings()
    s.verbose = False
    s.max_threads = 1
    s.max_iter = 35
    s.equilibrate_max_iter = 3
    s.tol_gap_abs = s.tol_gap_rel = 1e-6
    s.tol_feas = 1e-6
    s.iterative_refinement_enable = False
    return s


class _CSC:
    """Pack small dense matrices directly into Clarabel's sorted CSC format."""
    has_canonical_format = True
    has_sorted_indices = True

    def __init__(self, x):
        self.shape = x.shape
        j, i = np.nonzero(x.T)
        self.indices = i.astype('i')
        self.indptr = np.empty(x.shape[1]+1, dtype='i')
        self.indptr[0] = 0
        np.cumsum(np.bincount(j, minlength=x.shape[1]), out=self.indptr[1:])
        self.data = x[i, j]



def solve(obs, jac, palm, grasp, squeeze, tracking, lo, hi, weight):
    """Preserve every measured point even outside the native solver's capacity."""
    response = normal_response(obs, jac, palm) * SCALE
    mask = response.any(axis=0) & ((lo != 0) | (hi != 0)) if squeeze else jac.any(axis=(0, 1))
    loaded = obs.loads > 0
    f = obs.loads[loaded]
    B = response[loaded][:, mask]
    G = grasp[:, loaded]
    normal, shear = G[:, :, 0], G[:, :, 1:].reshape(6, -1)
    n, d = B.shape
    # Unknowns are motion, wrench, shear and (during tracking) pressure excess.
    a, t = d + 6, d + 6 + 2*n
    size = t + int(not squeeze)
    diag, g = np.zeros(size), np.zeros(size)
    diag[:d] = .25 if squeeze else 1.125
    diag[d:a] = 1. if squeeze else .05 / max(1., weight)**2
    if not squeeze:
        diag[t] = .001
        g[:d] = -tracking[mask]
    P = np.diag(diag)
    if not squeeze:
        tangents = (jac[:, 1:] * SCALE).reshape(-1, 28)[:, mask]
        P[:d, :d] += 1.e3 * np.triu(tangents.T @ tangents)
    k = 6 + 2*d
    m = k + (0 if squeeze else 2)
    A = np.zeros((m + 3*n, size))
    b = np.zeros(m + 3*n)
    A[:6, :d] = -(normal @ B)
    A[:6, d:a] = np.eye(6)
    A[:6, a:t] = -shear
    b[:6] = normal @ f
    b[2] -= weight
    np.fill_diagonal(A[6:6+d, :d], 1.)
    np.fill_diagonal(A[6+d:k, :d], -1.)
    b[6:6+d], b[6+d:k] = hi[mask], -lo[mask]
    if not squeeze:
        A[k, :d] = B.sum(axis=0)
        A[k:m, t] = -1.
        b[k] = .2 - f.sum()
    A[m::3, :d] = -.6 * B
    b[m::3] = .6 * f
    np.fill_diagonal(A[m+1::3, a:t:2], -1.)
    np.fill_diagonal(A[m+2::3, a+1:t:2], -1.)
    cones = [cb.ZeroConeT(6), cb.NonnegativeConeT(m-6)] + [cb.SecondOrderConeT(3)]*n
    result = cb.DefaultSolver(_CSC(P), g, _CSC(A), b, cones, _solver_settings()).solve()
    if result.status not in (cb.SolverStatus.Solved, cb.SolverStatus.AlmostSolved) or result.r_prim >= 1.e-5:
        return None
    return np.asarray(result.x)[:t], np.flatnonzero(mask), B, normal, shear, f
