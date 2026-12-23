r"""Prepare the forward and inverse material actions from the same factors.

Use the plane tests in [bauer2011SecondOrderCurvedInterfaces, Eqs. (22)-(24)].
For the common tangent and the interior samples see the accompanying report.
"""

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from interface_geometry import fraction, minimum_image


def block(rows, cols, values, shape):
    """Assemble rectangular, possibly overlapping blocks by summing duplicate entries."""
    i, j = np.broadcast_arrays(rows[:, :, None], cols[:, None, :])
    out = sp.csr_matrix((values.ravel(), (i.ravel(), j.ravel())), shape=shape)
    out.eliminate_zeros()
    return out


def pools(g, faces, q):
    """Return one pool of unused homogeneous samples per component direction."""
    used = np.zeros(g.dim * g.size, dtype=bool)
    used[faces[np.any(q != 0, axis=2)]] = True
    free = (
        (g.beta == g.eps)
        & (abs(g.means() - 1 / g.eps) < 8 * np.finfo(float).eps)
        & ~used
        & ~np.tile(g.guard, g.dim)
    )
    return [np.flatnonzero(row) for row in free.reshape(g.dim, -1)]


def coordinates(index, g):
    """Cell-center coordinates, in units of a mesh interval."""
    return np.array(np.unravel_index(index, g.shape)).T.astype(float)


def nearest(g, slots, target, normal, axis):
    """Resolve an equal distance by the projection along the fitted normal.

    If a reflection or a rotation leaves that projection unchanged, compare
    offsets in cyclic order starting at the requested component.
    """
    tree = cKDTree(slots, boxsize=g.shape)
    distance, idx = tree.query(target, k=2)
    tied = distance[:, 0] == distance[:, 1]
    if np.any(tied):
        groups = tree.query_ball_point(target[tied], distance[tied, 0] + 1.0e-10)
        choices = np.concatenate(groups).astype(int)
        row = np.repeat(np.arange(tied.sum()), np.fromiter(map(len, groups), int))
        delta = minimum_image(slots[choices] - target[tied][row], g.shape)
        score = np.round((delta * normal[tied][row]).sum(axis=1), 10)
        order = (np.arange(3) + axis) % 3
        ranked = np.lexsort((*-delta[:, order[::-1]].T, -score, row))
        best = ranked[np.r_[True, np.diff(row[ranked]) != 0]]
        idx[tied, 0] = choices[best]
    return distance[:, 0], idx[:, 0]


def choose(g, pool, points, axis):
    """Reserve a distinct homogeneous sample, settling the most distant requests first."""
    unit = np.eye(g.dim)[axis]
    _, normal = g.planes(points)
    target = points - 0.5 * unit
    slots = coordinates(pool, g)
    free = np.ones(len(pool), bool)
    remaining = np.arange(len(points))
    chosen = np.empty(len(points), int)
    dist = np.empty(len(points))
    while len(remaining):
        avail = np.flatnonzero(free)
        d, p = nearest(g, slots[avail], target[remaining], normal[remaining], axis)
        delta = minimum_image(slots[avail[p]] - target[remaining], g.shape)
        order = (np.arange(3) + axis) % 3
        priority = np.lexsort((*delta[:, order[::-1]].T, -d))
        take = priority[np.unique(p[priority], return_index=True)[1]]
        chosen[remaining[take]] = pool[avail[p[take]]] + axis * g.size
        dist[remaining[take]] = d[take]
        free[avail[p[take]]] = False
        remaining = np.delete(remaining, take)
    return chosen, dist


def assemble(beta, faces, q, h, k, avg, eps):
    """Evaluate both triangular factorizations. Only the small group means need an inverse."""
    idx = np.arange(len(k) * q.shape[2]).reshape(len(k), -1)
    shape = (idx.size, idx.size)
    Q = block(faces, idx, q, avg.shape) @ avg.T
    H = sp.diags(1 / beta) + avg @ block(idx, idx, h, shape) @ avg.T
    ident = sp.eye(len(beta), format="csr")
    xi = ((ident - Q.T) @ H @ (ident - Q)).tocsr()
    small = np.eye(idx.shape[1]) + eps * h / k[:, None, None]
    if np.min(np.linalg.eigvalsh(small)) < 0.49:
        raise ValueError("Ill-conditioned interior block")
    inv = -(eps**2) * np.linalg.solve(small, h)
    hi = sp.diags(beta) + avg @ block(idx, idx, inv, shape) @ avg.T
    m = ((ident + Q) @ hi @ (ident + Q.T)).tocsr()
    return xi, m


def projections(g, j):
    """Store one vector for the coupling and one for the symmetric correction per face."""
    s, n = g.planes(g.points + 0.5 * np.eye(g.dim)[j])
    t = n[:, j]
    w = 1 + (1 / g.eps - 1) * fraction(s, t[:, None])
    f = g.band + j * g.size
    a = t * w / ((1 - t * t) / g.eps**2 + (t * w) ** 2)
    b = 1 + (1 - a * t * w) * (g.beta[f] - 1) + a * t * (1 - w)
    v = np.eye(g.dim)[j] / g.eps + ((w - 1 / g.eps) * t)[:, None] * n
    p = n - a[:, None] * v
    return s, t, f, b, p, v


def incidences(g):
    """The sign is positive when the face is at the positive side of the cell."""
    beta = g.beta.copy()
    parts = []
    for j in range(g.dim):
        s, t, f, b, p, v = projections(g, j)
        beta[f] = np.where(g.guard[g.band], g.beta[f], b)
        for sign in (1, -1):
            u = s - 0.5 * sign * t
            xi = sign * u * (g.beta[f] / np.where(u > 0, g.eps, 1.0) - 1)
            row = xi[:, None] * p
            keep = (np.linalg.norm(row, axis=1) > 1.0e-13) & ~g.guard[g.band]
            cell = (
                g.band
                if sign == 1
                else ((g.points + np.eye(g.dim, dtype=int)[j]) % g.shape) @ g.stride
            )
            parts.append((cell[keep], f[keep], row[keep], v[keep]))
    return beta, tuple(np.concatenate(items) for items in zip(*parts))


def terms(g):
    """Gather incidences of a single cell and take the symmetric part of the small block."""
    beta, (cell, f, row, v) = incidences(g)
    centers, idx = np.unique(cell, return_inverse=True)
    faces = g.incident(centers)
    cols = f // g.size + g.dim * (f % g.size != cell)
    assert np.all(faces[idx, cols] == f)
    q = np.zeros((*faces.shape, g.dim))
    z = np.zeros_like(q)
    q[idx, cols], z[idx, cols] = row, v
    h = np.swapaxes(q, 1, 2) @ z
    return centers, faces, beta, q, 0.5 * (h + np.swapaxes(h, 1, 2))


def rank_cost(faces, beta, q, h):
    """Keep the rank-one terms of the weighted Schwarz inequality within each cell."""
    ell = np.linalg.norm(q, axis=2)
    d = np.bincount(faces.ravel(), ell.ravel(), minlength=len(beta))
    den = ell * (beta[faces] - 1.0)
    if np.any((den <= 0) & (ell > 0)):
        raise ValueError("Nonpositive gap on an active row")
    weight = np.divide(d[faces], den, out=np.zeros_like(ell), where=den > 0)
    add = np.swapaxes(q, 1, 2) @ (weight[:, :, None] * q)
    return np.linalg.eigvalsh(h + add)[:, -1]


def requirements(g, faces, beta, q, h):
    """Choose the smallest integer meeting both sufficient bounds, with no cap on demand."""
    eig = np.linalg.eigvalsh(h)
    small = np.maximum(1, np.ceil(-2 * g.eps * eig[:, 0]).astype(int))
    cost = rank_cost(faces, beta, q, h)
    if not np.isfinite(cost).all() or np.min(beta) < 1 - 1.0e-13:
        raise ValueError("Nonpositive gap on an active row")
    count = np.maximum(small, np.ceil(cost / (1 - 1 / g.eps)).astype(int))
    info = dict(
        schur_excess=float(np.max(cost / count - (1 - 1 / g.eps))),
        active=len(count),
        triplets=int(count.sum()),
        max_per_cell=int(count.max()),
        extra=int((count - small).sum()),
    )
    return count, info


def allocate(g, centers, faces, q, count, info):
    """Select the component samples as for the original interior construction."""
    avail = pools(g, faces, q)
    info["capacity"] = min(map(len, avail))
    if info["capacity"] < count.sum():
        raise ValueError("Insufficient samples for the Schur allocation")
    jobs = np.repeat(np.arange(len(centers)), count)
    pos = coordinates(centers[jobs], g)
    pairs = [choose(g, pool, pos, j) for j, pool in enumerate(avail)]
    rows = np.column_stack([p[0] for p in pairs])
    d = np.stack([p[1] for p in pairs])
    info.update(reach=float(d.max()), mean_reach=float(d.mean()), vacuum=True)
    col = jobs[:, None] * g.dim + np.arange(g.dim)
    return sp.csr_matrix(
        (1 / count[jobs].repeat(g.dim), (rows.ravel(), col.ravel())),
        shape=(len(g.beta), g.dim * len(count)),
    )


def facewise(g):
    """Assemble the two factors, checking the curl condition during construction."""
    centers, faces, beta, q, h = terms(g)
    if not len(centers):
        if g.guard.any():
            raise ValueError("No resolved surface patch")
        return sp.diags(1 / beta).tocsr(), sp.diags(beta).tocsr(), dict(triplets=0)
    count, info = requirements(g, faces, beta, q, h)
    avg = allocate(g, centers, faces, q, count, info)
    beta[avg.nonzero()[0]] = g.eps
    return (*assemble(beta, faces, q, h, count, avg, g.eps), info)
