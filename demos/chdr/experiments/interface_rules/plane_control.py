r"""Comparison only. Restrict the first construction to its stated geometries.

For the triangular prism use the mixed relation and the half-space test of
the planar derivation, Secs. 5 and 10. For curved bodies record the separate
diagonal approximation from Sec. 10. It has no coupled plane terms.
The three-dimensional update in prepare.py does not import this module.
"""

from itertools import product
import numpy as np
import scipy.sparse as sp

from interface_geometry import centers, Surface
from prepare import check, corrections, gradient, region, save, upper


def slab(case, shape, h, first):
    """Use the exact layer fractions [hirono2000SecondOrderCondition]."""
    body, eps = case["body"], case["eps"]
    x = first[0] + h * centers(shape)[:, 0]

    def overlap(start):
        return np.clip(
            (np.minimum(start + h, body["right"]) - np.maximum(start, body["left"])) / h, 0, 1
        )

    volume = overlap(x - 0.5 * h)
    w = 1 + (1 / eps - 1) * overlap(x)
    tangential = 1 + (eps - 1) * volume
    diag = np.r_[1 / w, tangential, tangential]
    return sp.diags(1 / diag).tocsr(), sp.diags(diag).tocsr(), volume


def diagonal(epsilon, eps, shape, h, first):
    """Use the link on the dominant axis of a fitted plane and area means on the other two."""
    sample = lambda p: epsilon(first + (p % shape) * h) > 1
    g = Surface(sample, shape, eps, 42)
    diag = g.beta.copy()
    w = g.means()
    for j in range(3):
        _, normal = g.planes(g.points + 0.5 * np.eye(3)[j])
        ids = g.band[np.argmax(abs(normal), axis=1) == j] + j * g.size
        diag[ids] = 1 / w[ids]
    return sp.diags(1 / diag).tocsr(), sp.diags(diag).tocsr(), g.volume


def sides(vertices):
    """Signed distance increases toward the inside of a counterclockwise polygon."""
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        unit = (b - a) / np.linalg.norm(b - a)
        yield a, b, np.array([-unit[1], unit[0]])


def distance(points, side):
    """Signed distance to the supporting line, in mesh intervals."""
    a, _, normal = side
    return (points - a) @ normal


def clip(vertices, side):
    """Clip a convex polygon by one closed half-plane."""
    result = []
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        u, v = distance(a, side), distance(b, side)
        if u >= 0:
            result.append(a)
        if (u >= 0) != (v >= 0):
            result.append(a + u / (u - v) * (b - a))
    return result


def cell_areas(points, planes):
    """Compute the exact section area of every cut cell by polygon clipping."""
    corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    margins = np.stack([distance(points, side) - 0.5 * abs(side[2]).sum() for side in planes])
    widths = np.array([abs(side[2]).sum() for side in planes])
    volume = (margins.min(axis=0) >= 0).astype(float)
    cut = (volume == 0) & np.all(margins + widths[:, None] > 0, axis=0)
    for i in np.flatnonzero(cut):
        poly = list(corners + points[i])
        for side in planes:
            poly = clip(poly, side)
        if poly:
            x, y = (np.array(poly) - points[i]).T
            volume[i] = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) * 0.5
    return np.clip(volume, 0, 1)


def segment(points, j, planes):
    """Intersect unit segments parallel to j with all half-spaces."""
    lo, hi = np.full(len(points), -0.5), np.full(len(points), 0.5)
    weight = np.ones(len(points))
    for side in planes:
        s = distance(points, side)
        n = side[2][j]
        if n > 0:
            lo = np.maximum(lo, -s / n)
        elif n < 0:
            hi = np.minimum(hi, -s / n)
        else:
            weight *= np.where(s == 0, 0.5, s > 0)
    return weight * np.maximum(hi - lo, 0.0)


def edge(points, j, planes, eps):
    """At an edge choose the dominant direction of the closest finite side."""
    distances = []
    for a, b, _ in planes:
        t = np.clip(((points - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        distances.append(np.linalg.norm(points - a - t[:, None] * (b - a), axis=1))
    major = np.array([np.argmax(abs(side[2])) for side in planes])
    w = 1 + (1 / eps - 1) * segment(points, j, planes)
    beta = 1 + (eps - 1) * segment(points, 1 - j, planes)
    return np.where(major[np.argmin(distances, axis=0)] == j, w, 1 / beta)


def assignment(points, planes):
    """Test every vertex of the box clipped by one side against the other planes."""
    corners = points[:, None, :] + 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    labels = np.full(len(points), -1)
    for k, side in enumerate(planes):
        s = distance(corners, side)
        t = np.roll(s, -1, axis=1)
        cross = s * t < 0
        fraction = s / np.where(cross, s - t, 1.0)
        ok = (s.min(axis=1) <= 0) & (s.max(axis=1) >= 0)
        for l, other in enumerate(planes):
            if l == k:
                continue
            u = distance(corners, other)
            v = u + fraction * (np.roll(u, -1, axis=1) - u)
            ok &= np.all((s < 0) | (u >= -1.0e-12), axis=1)
            ok &= np.all(~cross | (v >= -1.0e-12), axis=1)
        labels[ok] = k
    return labels


def infinite_plane(points, side, shape, eps):
    """Form the mixed law by expanding the constant traces of a single plane.

    See [bauer2011SecondOrderCurvedInterfaces, Eqs. (22)-(24)] for the traces.
    The four corner contributions follow by multiplying the two projected means.
    """
    n = side[2]
    p = int(np.argmax(abs(n)))
    q = 1 - p
    s = distance(points, side)
    inv = lambda d: 1 + (1 / eps - 1) * np.clip(0.5 + (s + 0.5 * n[d]) / abs(n[d]), 0, 1)
    area = lambda d: 1 + (eps - 1) * np.clip(0.5 + (s + 0.5 * n[d]) / abs(n[1 - d]), 0, 1)
    if n[q] == 0:
        return p, inv(p), area(q), sp.csr_matrix((len(s), len(s)))
    w, beta = inv(q), area(p)
    pairs = corners(s, n, p, q, w, beta, shape, eps)
    return p, inv(p) + n[q] / n[p] * (pairs.T @ w), area(q) + n[q] / n[p] * (pairs @ beta), pairs


def corners(s, n, p, q, w, beta, shape, eps):
    """Store a corner once with its two signed offsets from the center."""
    stride = np.array([shape[1], 1])
    pairs = sp.csr_matrix((len(s), len(s)))
    for a, b in product((-1, 1), repeat=2):
        t = s + 0.5 * (a * n[p] + b * n[q])
        ids = np.flatnonzero(s * t < 0)
        x = ids - (a < 0) * stride[p]
        y = ids - (b < 0) * stride[q]
        keep = (
            (x >= 0)
            & (y >= 0)
            & ((x // stride[p]) % shape[p] < shape[p] - 1)
            & ((y // stride[q]) % shape[q] < shape[q] - 1)
        )
        x, y, ids = x[keep], y[keep], ids[keep]
        jump = np.where(s[ids] < 0, eps - 1, 1 / eps - 1)
        value = a * b * s[ids] * t[ids] * jump / (n[p] ** 2 + n[q] ** 2 * w[y] * beta[x])
        pairs += sp.csr_matrix((value, (y, x)), shape=pairs.shape)
    return pairs


def section(points, planes, shape, eps):
    """Keep both directions of each pair only if both samples belong to the same plane."""
    positions = [points + 0.5 * b for b in np.eye(2)]
    labels = [assignment(p, planes) for p in positions]
    diag = [edge(positions[j], j, planes, eps) for j in range(2)]
    size = len(points)
    qmat = sp.csr_matrix((2 * size, 2 * size))
    for k, side in enumerate(planes):
        p, r, b, pairs = infinite_plane(points, side, shape, eps)
        q = 1 - p
        diag[p] = np.where(labels[p] == k, r, diag[p])
        diag[q] = np.where(labels[q] == k, 1 / b, diag[q])
        y, x = pairs.nonzero()
        keep = (labels[q][y] == k) & (labels[p][x] == k)
        qmat += sp.csr_matrix(
            (pairs.data[keep], (y[keep] + q * size, x[keep] + p * size)), shape=qmat.shape
        )
    d = np.concatenate(diag)
    if not np.all(d > 0):
        raise ValueError("Indefinite plane factors")
    eye = sp.eye(2 * size, format="csr")
    return (
        (eye - qmat.T) @ sp.diags(d) @ (eye - qmat),
        (eye + qmat) @ sp.diags(1 / d) @ (eye + qmat.T),
        qmat.nnz,
    )


def prism(case, shape, h, first, info):
    """Repeat the analytic section of the comparison prism along its axis."""
    eps = case["eps"]
    planes = list(sides(np.array(case["body"]["vertices"]) / h))
    points = centers(shape[:2]) + first[:2] / h
    volume = cell_areas(points, planes)
    axial = 1 + (eps - 1) * volume
    xi, m, info["pairs"] = section(points, planes, shape[:2], eps)
    g = abs(gradient(shape[:2]))
    lap = g.T @ g + 4 * sp.eye(len(volume))
    info["curl"] = upper(abs(xi) @ sp.block_diag((lap, lap)) / 12)
    extend = lambda mat: sp.kron(mat, sp.eye(shape[2]), format="csr")
    return (
        extend(sp.block_diag((xi, sp.diags(1 / axial)))),
        extend(sp.block_diag((m, sp.diags(axial)))),
        np.repeat(volume, shape[2]),
    )


def limited(file, case, epsilon, shape, h, first):
    """Write the comparison table and indicate whether a plane law applies."""
    values = epsilon(first + h * centers(shape)).reshape(shape)
    name = case["body"]["kind"]
    info = dict(curl=1.0, control="planar")
    if name == "vacuum":
        return save(file, values, 1.0, np.empty(0, int), sp.csr_matrix((0, 0)))
    if name == "slab":
        xi, m, volume = slab(case, shape, h, first)
    elif name == "prism":
        xi, m, volume = prism(case, shape, h, first, info)
    else:
        info["control"] = "diagonal"
        xi, m, volume = diagonal(epsilon, case["eps"], shape, h, first)
    chi = 1 + (case["eps"] ** 2 - 1) * volume
    info["step"] = min(check(shape, xi, m, chi, info), 1 / np.sqrt(max(1.0, info["curl"])))
    sites = region(values, xi, m, chi)
    rows = corrections(values, xi, m, chi, sites)
    info.update(save(file, values, info["step"], sites, rows))
    return info
