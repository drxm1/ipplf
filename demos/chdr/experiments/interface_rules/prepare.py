r"""Prepare one periodic O1-VS update from a function of physical position.

All spatial differences here omit the common inverse spacing. The C++ step
restores it. See [chew2014generalizedgauge, Eqs. (16)-(18)] and
[ryu2016potentialfdtd, App. A]. The factorization, step tests and sparse
corrections are derived in the accompanying report.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from interface_geometry import Surface, phases
from interface_material import facewise


def certificate(a, passes=8):
    """An induced norm bound at each pass, even if the vectors do not converge."""
    v = np.ones(a.shape[0])
    worst = []
    for _ in range(passes):
        av = a @ v
        worst.append(float(np.max(av / v)))
        v = np.maximum(av, 1.0e-14)
    return worst


def gradient(shape, sites=None):
    """Forward differences restricted to the chosen rows and columns."""
    ids = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    if sites is None:
        sites = ids.ravel()
    local = np.full(ids.size, -1, dtype=np.int32)
    local[sites] = np.arange(len(sites))
    ds = []
    eye = sp.eye(len(sites), format="csr")
    for axis in range(len(shape)):
        plus = local[np.roll(ids, -1, axis).ravel()[sites]]
        mask = plus >= 0
        shift = sp.csr_matrix(
            (np.ones(mask.sum()), (np.flatnonzero(mask), plus[mask])), shape=eye.shape
        )
        ds.append(shift - eye)
    return sp.vstack(ds, format="csr")


def band_test(a):
    """Try a positive vector constant outside the band using a local Dirichlet solve.

    Only the final inequality gives the certificate. A negative solution,
    an inaccurate solve or a failure at any exterior row rejects the trial.
    """
    ones = np.ones(a.shape[0])
    rows = a @ ones
    loose = rows > 1 + 5.0e-12
    if not np.any(loose):
        return float(rows.max())
    region = loose.copy()
    best = float(rows.max())
    for width in range(1, 9):
        region |= a @ region.astype(float) > 0
        if width in (2, 4, 8) and region.sum() <= 12000:
            best = min(best, try_region(a, rows, region))
            if best <= 1.0 + 1.0e-13:
                break
    return best


def try_region(a, rows, region):
    """Solve with exterior values one. Check the resulting vector on every row."""
    ids = np.flatnonzero(region)
    b = a[ids][:, ids].tocsc()
    v = np.ones_like(rows)
    v[ids] = sla.spsolve(sp.eye(len(ids), format="csc") - b, rows[ids] - b @ v[ids] + 1.0e-9)
    return float(np.max((a @ v) / v)) if np.all(v > 0) and np.all(np.isfinite(v)) else np.inf


def upper(a):
    """Use a local positive trial only if the cheaper tests leave a gap."""
    best = min(certificate(a))
    if best > 1.0 + 1.0e-13:
        best = min(best, band_test(a))
    if not np.isfinite(best):
        raise ValueError("Nonfinite step bound")
    return best


def check(shape, xi, m, chi, info):
    """The local Schur test bounds the curl. Test the scalar potential separately."""
    identity = sp.eye(xi.shape[0], format="csr")
    inverse = float(abs(xi @ m - identity).max())
    symmetry = float(max(abs(xi - xi.T).max(), abs(m - m.T).max()))
    if not max(inverse, symmetry) < 1e-10 or not np.all(chi >= 1):
        raise ValueError("Inconsistent material factors")
    g = gradient(shape)
    gauge = upper(abs(g.T @ m @ g) @ sp.diags(1 / chi) / 12)
    if not np.isfinite(gauge):
        raise ValueError("Nonfinite scalar step bound")
    info.update(inverse=inverse, symmetry=symmetry, gauge=gauge)
    return 1 / np.sqrt(max(1.0, gauge))


def maps(query, values, media, rounds, info):
    """Use the same three-dimensional incidence rule for every surface."""
    low = media[0]
    eps = media[-1] / low

    def inside(points):
        samples = query(points)
        if not np.all((samples == low) | (samples == media[-1])):
            raise ValueError("An additional material appeared in a subcell query")
        return samples > low

    g = Surface(inside, values.shape, eps, rounds)
    xi, m, details = facewise(g)
    info.update(details)
    info.update(
        roots=len(g.roots), flagged_roots=int(g.edges.sum()), guard_cells=int(g.guard.sum())
    )
    chi = (1 + (eps**2 - 1) * g.volume) * low**2
    xi, m = xi / low, m * low
    info["step"] = check(values.shape, xi, m, chi, info)
    return xi, m, chi


def harmonic(values):
    """Reproduce the diagonal control [O1VSCoefficients.h] for an integration check."""
    inv = np.concatenate([0.5 / values + 0.5 / np.roll(values, -1, j) for j in range(3)]).ravel()
    return sp.diags(inv).tocsr(), sp.diags(1 / inv).tocsr(), values.ravel() ** 2


def region(values, xi, m, chi):
    """Include both derivative layers about all nonuniform entries."""
    e = values.ravel()
    different = chi != e**2
    for a, diag in ((xi, 1 / e), (m, e)):
        changed = (a.diagonal() != np.tile(diag, 3)) | (np.diff(a.indptr) > 1)
        different |= changed.reshape(3, -1).any(axis=0)
    mask = different.reshape(values.shape)
    for j in range(3):
        mask |= values != np.roll(values, 1, j)
    for _ in range(3):
        mask = mask | np.logical_or.reduce(
            [np.roll(mask, i, j) for j in range(3) for i in (-1, 1)]
        )
    return np.flatnonzero(mask)


def corrections(values, xi, m, chi, sites):
    r"""Subtract the local constant-medium acceleration on each row.

    With \f$S\f$ the diagonal of center values and \f$V=-G^*\f$, use
    \f$D=X^{-1}VM-S^{-1}V\f$. The scalar correction is \f$DG\f$.
    The vector correction is \f$(\Xi-S^{-1})(L-GV)+GD+[G,S^{-1}]V\f$
    where \f$L=VG\f$ acts component by component. This follows by expansion
    from the staggered potential equations [chew2014generalizedgauge, Sec. 2].
    """
    vec = (sites + np.arange(3)[:, None] * values.size).ravel()
    g = gradient(values.shape, sites)
    v = -g.T
    s = 1 / values.ravel()[sites]
    a, b = sp.diags(s), sp.diags(np.tile(s, 3))
    j = xi[vec][:, vec] - b
    d = sp.diags(1 / chi[sites]) @ v @ m[vec][:, vec] - a @ v
    lap = sp.block_diag([v @ g] * 3, format="csr")
    r = j @ lap - (j @ g) @ v + g @ d + (g @ a - b @ g) @ v
    phi = sp.block_diag((d @ g, r), format="csr")
    src = sp.block_diag((sp.diags(1 / chi[sites] - s**2), j), format="csr")
    return sp.hstack((phi, src), format="csr")


def save(file, values, step, sites, rows):
    """Write nonempty rows only. A negative column denotes a source component."""
    rows.eliminate_zeros()
    active = np.flatnonzero(np.diff(rows.indptr))
    rows = rows[active]
    ids = (4 * sites + np.arange(4)[:, None]).ravel()
    columns = np.r_[ids, -ids - 1][rows.indices]
    if not np.isfinite(rows.data).all() or max(4 * values.size, rows.nnz) >= 2**31:
        raise ValueError("Invalid coefficient or oversized sparse table")
    with open(file, "wb") as output:
        np.array([*values.shape, len(active), rows.nnz], np.int32).tofile(output)
        np.array([step], np.float64).tofile(output)
        values.astype(np.float64, copy=False).tofile(output)
        for indices in (ids[active], rows.indptr, columns):
            indices.astype(np.int32, copy=False).tofile(output)
        rows.data.tofile(output)
    return dict(rows=len(active), entries=rows.nnz)


def prepare(file, epsilon, shape, h, first, control=False):
    """Query epsilon at physical positions. The mesh is periodic and cubic in spacing."""

    def query(p):
        return np.asarray(epsilon(first + h * (p % shape)), dtype=float)

    if len(shape) != 3 or min(shape) < 8:
        raise ValueError("Need at least eight intervals on each periodic axis")
    values, media = phases(query, shape)
    info = dict(media=media.tolist(), step=1.0, guard_cells=0)
    if len(media) == 1:
        info.update(save(file, values, 1.0, np.empty(0, int), sp.csr_matrix((0, 0))))
        return info
    # Resolve shifted planes to near floating-point precision in this comparison.
    rounds = 42
    xi, m, chi = harmonic(values) if control else maps(query, values, media, rounds, info)
    sites = region(values, xi, m, chi)
    rows = corrections(values, xi, m, chi, sites)
    info.update(save(file, values, info["step"], sites, rows))
    return info
