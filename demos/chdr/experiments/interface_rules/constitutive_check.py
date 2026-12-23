r"""Measure the constitutive defect independently of the pulse comparison.

For a dielectric sphere in uniform electrostatic fields, match the potential
and the normal displacement at its surface [chew2014generalizedgauge, Sec. 3].
Use the potential differences and the circulation of an auxiliary vector
potential for the displacement [clemens2001FiniteIntegration, Sec. 1].
The derivation is in the report. Columns represent three independent applied
fields. The exterior formula extends beyond the integration box. Only the
material mapping is tested here, without a periodic electrostatic solve.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from compare import material
from interface_geometry import centers, Surface
from interface_material import block, terms
from plane_control import diagonal
from prepare import harmonic, maps, phases


def potential(x, radius, contrast):
    r"""Coefficients of \f$\phi=-(1-kR^3/\max(r,R)^3)\,a\cdot x\f$."""
    r = np.maximum(radius, np.linalg.norm(x, axis=1))
    return x * (contrast * (radius / r) ** 3 - 1)[:, None]


def exterior(a, b, squared):
    r"""Integral of \f$(b_0^2+t^2)^{-3/2}\f$ outside the sphere on one side of zero.

    Here squared denotes the squared perpendicular distance to the line.
    Rationalize the endpoint difference to avoid cancellation near the axis.
    """
    active = b > a
    result = np.zeros_like(a)
    x, y = a[active], b[active]
    l = np.sqrt(squared[active] + x * x)
    r = np.sqrt(squared[active] + y * y)
    result[active] = (y - x) * (x + y) / (l * r * (y * l + x * r))
    return result


def radial_mean(x, axis, h, radius):
    r"""Mean of \f$(R/\max(r,R))^3\f$ on an edge, splitting at both exact crossings."""
    u = x[:, axis]
    square = np.sum(np.delete(x, axis, axis=1) ** 2, axis=1)
    crossing = np.sqrt(np.maximum(0.0, radius**2 - square))
    a, b = u - 0.5 * h, u + 0.5 * h
    inside = np.maximum(0.0, np.minimum(b, crossing) - np.maximum(a, -crossing))
    right = exterior(np.maximum(a, crossing), b, square)
    left = exterior(np.maximum(-b, crossing), -a, square)
    return (inside + radius**3 * (left + right)) / h


def vector_mean(x, axis, h, radius, contrast):
    r"""Mean along an edge of the component of \f$(1/2+kR^3/\max(r,R)^3)\,a\times x\f$."""
    alpha = 0.5 + contrast * radial_mean(x, axis, h, radius)
    return np.cross(x, np.eye(3)[axis]) * alpha[:, None]


def area_mean(x, axis, h, radius, contrast):
    """Use Stokes' theorem on the square perpendicular to axis and centered at x."""
    j, k = (axis + 1) % 3, (axis + 2) % 3
    result = np.zeros_like(x)
    for sign in (-1, 1):
        step = sign * 0.5 * h * np.eye(3)
        result += sign * vector_mean(x + step[j], k, h, radius, contrast)
        result -= sign * vector_mean(x + step[k], j, h, radius, contrast)
    return result / h


def lifts(shape, h, first, body, eps):
    """The same field satisfies both interface conditions by construction."""
    radius = body["radius"]
    k = (eps - 1) / (eps + 2)
    x = first + h * centers(shape) - body["center"]
    e = np.empty((3, len(x), 3))
    d = np.empty_like(e)
    for part in np.array_split(np.arange(len(x)), 1 + len(x) // 32768):
        start = x[part]
        phi = potential(start, radius, k)
        for j, b in enumerate(np.eye(3)):
            e[j, part] = (phi - potential(start + h * b, radius, k)) / h
            d[j, part] = area_mean(start + 0.5 * h * b, j, h, radius, k)
    return e.reshape(-1, 3), d.reshape(-1, 3)


def defects(e, d, xi, m, h):
    r"""Upper and lower forms of the relaxed defect for every applied polarization.

    The two matrices differ by the positive form
    \f$h^3 (M e-d)^T M^{-1} (M e-d)\f$. Use the original assembled matrices
    and check the identity independently of either quadratic form.
    """
    r = m @ e - d
    high = h**3 * (e.T @ r)
    low = h**3 * (d.T @ (e - xi @ d))
    gap = h**3 * (r.T @ (xi @ r))
    error = float(np.max(abs(high - low - gap)))
    if error > 1.0e-10 or np.linalg.eigvalsh(gap)[0] < -1.0e-12:
        raise ValueError("Inconsistent constitutive defect matrices")
    bound = max(np.linalg.norm(0.5 * (z + z.T), 2) for z in (high, low))
    return dict(
        primal=high.tolist(),
        dual=low.tolist(),
        gap=gap.tolist(),
        identity=error,
        enclosure=float(bound),
        floor=float(np.linalg.eigvalsh(0.5 * (low + low.T))[0]),
        width=float(np.linalg.norm(gap, 2)),
        variation=float(h**3 * np.linalg.norm(r, axis=1).sum()),
    )


def one_group(query, shape, eps):
    r"""Test the Schur condition with just one interior group per active cell.

    A Rayleigh quotient above unity disproves the sufficient curl certificate
    \f$M\ge I\f$ for that choice. A quotient below one proves nothing.
    No pulse or receiver enters this diagnostic.
    """
    g = Surface(lambda p: query(p) > 1, shape, eps, 42)
    _, faces, beta, p, z = terms(g)
    ids = np.arange(3 * len(z)).reshape(-1, 3)
    active, indices = np.unique(faces, return_inverse=True)
    q = block(indices.reshape(faces.shape), ids, p, (len(active), ids.size))
    gap = beta[active] - 1.0
    inv = np.divide(1.0, gap, out=np.zeros_like(gap), where=gap > 0)
    schur = block(ids, ids, z, (ids.size,) * 2) + q.T @ sp.diags(inv) @ q
    a = schur / (1 - 1 / eps)
    _, y = sla.eigsh(a, k=1, which="LA", tol=1.0e-7, v0=np.linspace(1.0, 2.0, ids.size))
    quotient = (y.T @ (a @ y)).item() / (y.T @ y).item()
    return dict(
        rayleigh=quotient, least_scaled=float(1 + eps * np.linalg.eigvalsh(z)[:, 0].min())
    )


def measure(case, n):
    """Apply the three stored material laws to the same analytic samples."""
    shape = (n, n, n)
    h = 1.0 / n
    first = np.full(3, -0.5)
    eps = case["eps"]
    epsilon = material(case)
    query = lambda p: epsilon(first + h * (p % shape))
    values, media = phases(query, shape)
    e, d = lifts(shape, h, first, case["body"], eps)
    info = one_group(query, shape, eps)
    xi, m, _ = maps(query, values, media, 42, info)
    out = dict(general=defects(e, d, xi, m, h))
    xi, m, _ = diagonal(epsilon, eps, shape, h, first)
    out["diagonal"] = defects(e, d, xi, m, h)
    xi, m, _ = harmonic(values)
    out["stock"] = defects(e, d, xi, m, h)
    return dict(n=n, eps=eps, geometry=case["body"], setup=info, methods=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    body = dict(kind="sphere", radius=0.25, center=[0.0123, -0.0167, 0.0079])
    for eps in (2.13, 11.7):
        for n in (48, 64, 80, 96):
            row = measure(dict(body=body, eps=eps), n)
            rows.append(row)
            print(eps, n, [round(v["enclosure"], 8) for v in row["methods"].values()], flush=True)
            args.output.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
