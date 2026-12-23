r"""Locate dielectric interfaces from point values of the relative permittivity.

The first center is the origin of the dimensionless coordinates used here.
The caller translates and scales them before querying the material.
See [bauer2011SecondOrderCurvedInterfaces, Sec. II] for the two integration
domains. Bisection, plane fits and the rejection tests are choices of this setup.
"""

from itertools import product
import numpy as np
from scipy.ndimage import label, binary_erosion
from scipy.spatial import cKDTree


def centers(shape):
    """Integer coordinates in the same order as the material table."""
    return np.indices(shape).reshape(len(shape), -1).T


def phases(query, shape):
    """Look for a jump along every coordinate, including shifted lattices.

    A finite set of point queries cannot exclude a wholly missed inclusion.
    Require a resolved interior for every detected high material component.
    """
    points = centers(shape)
    values = query(points).reshape(shape)
    media = np.unique(values)
    if not np.all(np.isfinite(media)) or media[0] < 1 or len(media) > 2:
        raise ValueError("Expected one or two finite scalar permittivities >= 1")
    for shift in ((0.37, -0.23, 0.41), (-0.21, 0.43, -0.32)):
        shifted = query(points + shift).reshape(shape)
        if not np.array_equal(np.unique(shifted), media):
            raise ValueError("Unresolved or inconsistent material samples")
        if len(media) == 2:
            check_components(shifted == media[-1])
    if len(media) == 2:
        check_components(values == media[-1])
    return values, media


def check_components(mask):
    """Require at least one center with six like neighbors in each body."""
    components, count = label(mask, structure=np.ones((3,) * 3))
    if len(np.unique(components[binary_erosion(mask)])) < count:
        raise ValueError("Unresolved material component")


def bracketed_roots(sample, grid, rounds):
    """On each center segment changing material, bisect to a physical interval of the requested width."""
    dim = grid.ndim
    changes = [grid != np.roll(grid, -1, axis=j) for j in range(dim)]
    direction, *index = np.nonzero(changes)
    left = np.column_stack(index).astype(float)
    axes = np.eye(dim)[direction]
    start = grid[tuple(index)]
    delta = axes.copy()
    for _ in range(rounds):
        delta *= 0.5
        same = sample(left + delta) == start
        left[same] += delta[same]
    return left + delta * 0.5, axes * (1 - 2 * start[:, None].astype(float))


def root_normals(roots, witnesses, shape):
    """Fit a plane through each crossing. The best resolved crossing orients its normal.

    The covariance is about the selected root. This avoids moving the fitted
    interface away from a measured crossing. Process in batches to bound storage.
    """
    tree = cKDTree(roots, boxsize=shape)
    normals, edges = [], []
    for block in np.array_split(roots, 1 + len(roots) // 2048):
        rows = tree.query_ball_point(block, 3.0)
        lengths = np.fromiter(map(len, rows), dtype=int)
        ids = np.repeat(np.arange(len(block)), lengths)
        cols = np.concatenate(rows)
        diff = minimum_image(roots[cols] - block[ids], shape)
        normal, residual = fit(diff, ids, witnesses[cols], lengths)
        normals.append(normal)
        edges.append(residual > 0.45)
    return np.vstack(normals), tree, np.concatenate(edges)


def fit(diff, ids, witnesses, lengths):
    """Smallest eigenvector of the covariance, signed by material-increasing crossings."""
    first = np.r_[0, np.cumsum(lengths[:-1])]
    cov = np.add.reduceat(diff[:, :, None] * diff[:, None, :], first, axis=0)
    eig, vec = np.linalg.eigh(cov)
    if np.any(eig[:, 1] <= 1.0e-10):
        raise ValueError("Unresolved tangent in crossing cloud")
    n = vec[:, :, 0]
    votes = np.sum(n[ids] * witnesses, axis=1)
    positive = np.maximum.reduceat(votes, first)
    negative = np.minimum.reduceat(votes, first)
    rms = np.sqrt(np.maximum(0.0, eig[:, 0]) / lengths)
    return n * np.where(positive > -negative, 1.0, -1.0)[:, None], rms


def fraction(distance, projection):
    """Fraction above zero of a rectangular section with the specified projected lengths.

    Integrate the tent distribution for three intervals. For very small
    intervals the limiting formula prevents division by zero.
    """
    lengths = np.sort(abs(projection), axis=1)[:, ::-1]
    a = lengths[:, 0]
    b = lengths[:, 1] if lengths.shape[1] >= 2 else np.zeros_like(a)
    c = lengths[:, 2] if lengths.shape[1] >= 3 else np.zeros_like(a)
    d = abs(distance)
    small = small_area(d, a, b)
    sel = (c > 1.0e-8 * a) & (d < 0.5 * (a + b + c))
    if np.any(sel):
        small[sel] = small_volume(d[sel], a[sel], b[sel], c[sel])
    return np.where(distance >= 0, 1 - small, small)


def small_area(d, a, b):
    """Smaller half-plane fraction. A coincident plane gets half weight."""
    out = np.where(d == 0, 0.5, 0.0)
    central = (a > 0) & (2 * d <= a - b)
    out[central] = 0.5 - d[central] / a[central]
    corner = (~central) & (2 * d < a + b)
    out[corner] = ((a + b)[corner] * 0.5 - d[corner]) ** 2 / (2 * a[corner] * b[corner])
    return out


def small_volume(d, a, b, c):
    """Integrate the piecewise quadratic rectangle fraction in its short direction."""
    half, u = c * 0.5, 0.5 * (a + b) - d
    lo, hi = u - half, u + half
    res = np.zeros_like(d)
    for l, r, corner in ((0, b, True), (b, a, False), (a, a + b, True)):
        x, y = np.maximum(lo, l), np.minimum(hi, r)
        m = (x + y) * 0.5
        v = m * m + (y - x) ** 2 / 12
        if corner:
            avg = (
                v / (2 * a * b)
                if np.isscalar(l)
                else 1 - ((a + b - m) ** 2 + (y - x) ** 2 / 12) / (2 * a * b)
            )
        else:
            avg = (m - 0.5 * b) / a
        res += np.maximum(0.0, y - x) * avg / c
    return np.clip(res, 0.0, 0.5)


def minimum_image(delta, shape):
    """Use the closest periodic image in each coordinate."""
    return delta - np.rint(delta / shape) * shape


class Surface:
    """Fit tangents at all crossings in three dimensions."""

    def __init__(self, sample, shape, eps, rounds):
        self.shape, self.dim, self.eps = shape, len(shape), float(eps)
        self.size = int(np.prod(shape))
        self.stride = np.cumprod((1, *shape[:0:-1]))[::-1]
        self.inside = sample(centers(shape))
        self.roots, axes = bracketed_roots(sample, self.inside.reshape(shape), rounds)
        self.normals, self.tree, self.edges = root_normals(self.roots, axes, shape)
        self.band = self.neighbors()
        self.points = np.array(np.unravel_index(self.band, shape)).T
        self.s, self.nu = self.planes(self.points)
        self.beta = self.areas()
        self.volume = self.inside.astype(float)
        self.volume[self.band] = fraction(self.s, self.nu)
        self.guard = np.zeros(self.size, bool)
        flagged = self.ambiguous(sample)
        if flagged.any():
            self.guard[self.band[flagged]] = True
            self.average_corners(sample, self.band[flagged], self.points[flagged])

    def ambiguous(self, sample):
        """Reject a tangent that assigns a remote vacuum point to the dielectric.

        A plane fitted across a tip can have the wrong orientation. Test the
        cell center and all three positive cell faces before assigning samples.
        """
        flagged = np.zeros(len(self.band), bool)
        if self.edges.any():
            flagged |= (
                cKDTree(self.roots[self.edges], boxsize=self.shape).query(self.points)[0] < 2.5
            )
        for offset in np.vstack((np.zeros(3), np.eye(3) * 0.5)):
            points = self.points + offset
            s, _ = self.planes(points)
            flagged |= (abs(s) > 0.25) & (sample(points) != (s > 0))
        return flagged

    def average_corners(self, sample, ids, points):
        """Use direct midpoint quadrature where a single plane gives a poor fit."""
        self.volume[ids] = self.mean(sample, points, range(self.dim))
        for j in range(self.dim):
            p = points + np.eye(self.dim)[j] * 0.5
            f = self.mean(sample, p, [d for d in range(self.dim) if d != j])
            _, normals = self.planes(p)
            major = np.argmax(abs(normals), axis=1) == j
            link = self.mean(sample, p[major], [j]) if major.any() else np.empty(0)
            beta = 1 + (self.eps - 1) * f
            beta[major] = 1 / (1 + (1 / self.eps - 1) * link)
            self.beta[j * self.size + ids] = beta

    def mean(self, sample, points, axes):
        """Average the high material indicator over a cell or one cell face."""
        x = (np.arange(12) + 0.5) / 12 - 0.5
        offsets = np.array(list(product(x, repeat=len(axes)))) @ np.eye(self.dim)[list(axes)]
        result = []
        for p in np.array_split(points, 1 + len(points) // 256):
            values = sample((p[:, None, :] + offsets).reshape(-1, self.dim))
            result.append(values.reshape(len(p), -1).mean(axis=1))
        return np.concatenate(result)

    def neighbors(self):
        """Cover cut cells and a layer of neighbors using a box about each crossing."""
        offsets = np.array(list(product(range(-2, 3), repeat=self.dim)))
        center = np.rint(self.roots).astype(int)
        mask = np.zeros(self.size, bool)
        for off in offsets:
            mask[((center + off) % self.shape) @ self.stride] = True
        return np.flatnonzero(mask)

    def planes(self, points):
        """Average equidistant tangents before projection on a symmetric geometry."""
        d, idx = self.tree.query(points, k=2)
        normals = self.normals[idx[:, 0]].copy()
        s = np.sum(normals * minimum_image(points - self.roots[idx[:, 0]], self.shape), axis=1)
        close = d[:, 1] - d[:, 0] < 1.0e-10
        if close.any():
            groups = self.tree.query_ball_point(points[close], d[close, 0] + 1.0e-10)
            lengths = np.fromiter(map(len, groups), int)
            roots = np.concatenate(groups).astype(int)
            start = np.r_[0, np.cumsum(lengths[:-1])]
            n = self.normals[roots]
            p = np.repeat(points[close], lengths, axis=0)
            distances = np.sum(n * minimum_image(p - self.roots[roots], self.shape), axis=1)
            avg = np.add.reduceat(n, start, axis=0)
            den = np.linalg.norm(avg, axis=1)
            valid = den > 0.5 * lengths
            which = np.flatnonzero(close)[valid]
            normals[which] = avg[valid] / den[valid, None]
            s[which] = np.add.reduceat(distances, start)[valid] / den[valid]
        return s, normals

    def areas(self):
        """Store each face mean only once, including the faces shared by two cut cells."""
        beta = np.tile(1 + (self.eps - 1) * self.inside, (self.dim, 1))
        for j in range(self.dim):
            s, n = self.planes(self.points + np.eye(self.dim)[j] * 0.5)
            beta[j, self.band] = 1 + (self.eps - 1) * fraction(s, np.delete(n, j, axis=1))
        return beta.ravel()

    def incident(self, indices):
        """Positive cell faces first, then negative cell faces, oriented along the positive axes."""
        pos = indices[:, None] + self.size * np.arange(self.dim)
        coords = np.column_stack(np.unravel_index(indices, self.shape))
        neg = pos - self.stride + (coords == 0) * self.stride * self.shape
        return np.hstack((pos, neg))

    def means(self):
        """Return inverse permittivity integrated along the links."""
        w = np.tile(np.where(self.inside, 1 / self.eps, 1.0), (self.dim, 1))
        for j in range(self.dim):
            s, n = self.planes(self.points + np.eye(self.dim)[j] * 0.5)
            w[j, self.band] = 1 + (1 / self.eps - 1) * fraction(s, n[:, j : j + 1])
        return w.ravel()
