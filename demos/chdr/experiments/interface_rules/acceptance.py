r"""Test the discrete perturbation criterion on prescribed planar and curved traces.

No numerical field values enter the geometry or the coefficients. Exact link and
area integrals below follow from the integral curl laws [clemens2001FiniteIntegration,
Sec. 1] and the continuity conditions [bauer2011SecondOrderCurvedInterfaces,
Eqs. (22)-(24)]. For the rotated ellipsoid the traces vary along the surface.
"""

from itertools import product
from pathlib import Path
import argparse
import json
import math

import numpy as np

from constitutive_check import defects
from interface_geometry import centers
from plane_control import diagonal
from prepare import harmonic, maps, phases

CONTRASTS = (3.5, 10.0)
NORMALS = ((1, 1, 0), (1, 2, 2), (2, -1, 3), (-1, 0, 2), (1, 1, 1))
H = np.array([[14.0, 2.0, -1.0], [2.0, 18.0, 3.0], [-1.0, 3.0, 21.0]])
CENTER = np.array([0.016, -0.013, 0.021])


def cdf(x, widths):
    """Volume below a plane in a box by simplex inclusion and exclusion.

    In positive projected coordinates the unbounded orthant cuts off a
    simplex. Subtract the translates outside each upper limit. In this test
    there are at most two axes of integration. Handle saturated cases first.
    """
    lengths = widths[widths > 0]
    if len(lengths) == 0:
        return np.where(x == 0, 0.5, x > 0)
    half = 0.5 * lengths.sum()
    result = (x >= half).astype(float)
    mask = abs(x) < half
    for bits in product((0, 1), repeat=len(lengths)):
        y = x[mask] + half - np.dot(bits, lengths)
        result[mask] += (-1) ** sum(bits) * np.maximum(0.0, y) ** len(lengths)
    result[mask] /= math.factorial(len(lengths)) * np.prod(lengths)
    return result


def high_fraction(phase, widths):
    """Distance in phase units from the midpoint of the high interval to the nearest copy."""
    x = (phase + 0.25) % 1 - 0.5
    return cdf(0.25 - x, widths) - cdf(-0.25 - x, widths)


def plane_samples(points, p, n, eps):
    """Two tangential degrees of freedom and one normal displacement."""
    unit = p / np.linalg.norm(p)
    normal = np.outer(unit, unit)
    tangent = np.eye(3) - normal
    e, d = [], []
    for j in range(3):
        phase = (points @ p + 0.5 * p[j]) / n - 0.137
        w = 1 + (1 / eps - 1) * high_fraction(phase, abs(p[j : j + 1]) / n)
        beta = 1 + (eps - 1) * high_fraction(phase, abs(np.delete(p, j)) / n)
        e.append(tangent[j] + w[:, None] * normal[j])
        d.append(beta[:, None] * tangent[j] + normal[j])
    return np.vstack(e), np.vstack(d)


def plane(p, eps, n):
    shape = (n,) * 3

    def query(points):
        phase = (points @ p / n - 0.137) % 1
        return np.where((phase > 0) & (phase < 0.5), eps, 1.0)

    values, media = phases(query, shape)
    info = {}
    xi, m, _ = maps(query, values, media, 42, info)
    e, d = plane_samples(centers(shape), p, n, eps)
    return dict(
        forward=float(abs(m @ e - d).max()), inverse=float(abs(xi @ d - e).max()), setup=info
    )


def level(x):
    """Signed quadratic defining function and its gradient in coordinates relative to the center."""
    return ((x @ H * x).sum(axis=1) - 1) / 10


def epsilon_f(x, j, h, eps):
    r"""Line mean of \f$\epsilon F\f$ on an edge oriented along j.

    Split at the two roots of the restriction of F to the line. Integrate
    the quadratic exactly by its value at the midpoint and its second moment.
    """
    a = H[j, j] / 10
    b = (x @ H[:, j]) / 5
    c = level(x)
    center = -b / (2 * a)
    radius = np.sqrt(np.maximum(0.0, center**2 - c / a))
    left, right = np.maximum(-h / 2, center - radius), np.minimum(h / 2, center + radius)
    length = np.maximum(0.0, right - left)
    mid = 0.5 * (left + right)
    high = length * (a * (mid**2 + length**2 / 12) + b * mid + c)
    return c + a * h * h / 12 + (eps - 1) * high / h


def displacement(x, j, h, eps):
    r"""Flux per unit area for all three fields \f$\nabla F\times a\f$.

    Circulate the continuous vector potential epsilon F a along the four cell
    edges. The unit basis vector a labels the columns of the resulting array.
    """
    u, v = (j + 1) % 3, (j + 2) % 3
    result = np.zeros_like(x)
    for sign in (-1, 1):
        step = sign * 0.5 * h * np.eye(3)
        result[:, v] += sign * epsilon_f(x + step[u], v, h, eps)
        result[:, u] -= sign * epsilon_f(x + step[v], u, h, eps)
    return result / h


def ellipsoid_samples(shape, h, first, eps):
    """Use the exact potential difference for the normal test. Its flux is affine."""
    x = first + h * centers(shape) - CENTER
    e = np.empty((3, len(x), 4))
    d = np.empty_like(e)

    def potential(p):
        f = level(p)
        return f / np.where(f < 0, eps, 1.0)

    for ids in np.array_split(np.arange(len(x)), 1 + len(x) // 32768):
        for j, b in enumerate(np.eye(3)):
            p = x[ids] + 0.5 * h * b
            grad = p @ H / 5
            e[j, ids, :3] = np.cross(b, grad)
            d[j, ids, :3] = displacement(p, j, h, eps)
            e[j, ids, 3] = (potential(x[ids] + h * b) - potential(x[ids])) / h
            d[j, ids, 3] = grad[:, j]
    return e.reshape(-1, 4), d.reshape(-1, 4)


def curved(n, eps):
    shape = (n,) * 3
    h, first = 1.0 / n, np.full(3, -0.5)
    epsilon = lambda points: np.where(level(points - CENTER) < 0, eps, 1.0)
    query = lambda p: epsilon(first + h * (p % shape))
    values, media = phases(query, shape)
    e, d = ellipsoid_samples(shape, h, first, eps)
    info = {}
    xi, m, _ = maps(query, values, media, 42, info)
    out = dict(general=defects(e, d, xi, m, h))
    xi, m, _ = diagonal(epsilon, eps, shape, h, first)
    out["diagonal"] = defects(e, d, xi, m, h)
    xi, m, _ = harmonic(values)
    out["stock"] = defects(e, d, xi, m, h)
    return dict(setup=info, methods=out)


def save(path, rows, case, calculation, *args):
    """Preserve rejected setups as well as completed measurements."""
    try:
        case.update(calculation(*args))
    except (ValueError, ArithmeticError) as problem:
        case["refused"] = str(problem)
    rows.append(case)
    print(
        case.get("p", "curved"),
        case["eps"],
        case["n"],
        case.get("refused", case.get("forward", "done")),
        flush=True,
    )
    path.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for eps in CONTRASTS:
        for p in NORMALS:
            save(args.output, rows, dict(p=p, eps=eps, n=48), plane, np.array(p), eps, 48)
        for n in (48, 64, 80, 96):
            save(args.output, rows, dict(eps=eps, n=n), curved, n, eps)


if __name__ == "__main__":
    main()
