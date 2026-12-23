"""Acceptance checks of the prepared O1-VS update. Run with a single MPI rank."""

import argparse
import os
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from compare import grid, material, run
from prepare import maps, phases, prepare


def rotated(epsilon, shape, h, first, order):
    """Build afresh. Undo the rotation on both indices of the material operators."""
    axes = list(order)
    layout = tuple(shape[j] for j in axes)

    def query(p):
        return epsilon(first + h * (p[:, np.argsort(axes)] % shape))

    values, media = phases(query, layout)
    info = {}
    xi, m, chi = maps(query, values, media, 42, info)
    ids = (
        np.arange(3 * values.size).reshape((3, *shape))[axes].transpose(0, *(j + 1 for j in axes))
    )
    permutation = np.argsort(ids.ravel())
    return (
        xi[permutation][:, permutation],
        m[permutation][:, permutation],
        chi[permutation[: values.size] % values.size],
        info,
    )


def permute(case):
    """Include all couplings, even those well inside the body."""
    shape, h, first = grid(case)
    eps = material(case)
    xi, m, chi, stats = rotated(eps, shape, h, first, (0, 1, 2))
    a, b, c, _ = rotated(eps, shape, h, first, (1, 2, 0))
    stats.update(
        delta_inverse=float(abs(a - xi).max()),
        delta_forward=float(abs(b - m).max()),
        delta_scalar=float(abs(c - chi).max()),
    )
    if case["body"]["kind"] in ("prism", "slab", "cylinder"):
        ids = np.roll(np.arange(3 * chi.size).reshape(3, *shape), 1, axis=-1).ravel()
        stats["translation"] = float(
            max(abs(m[ids][:, ids] - m).max(), abs(xi[ids][:, ids] - xi).max())
        )
    if max(stats[k] for k in stats if k.startswith("delta_") or k == "translation") > 1.0e-9:
        raise AssertionError(stats)
    stats["swap"] = swap_effect(case, shape, h, first, xi, m)
    return stats


def swap_effect(case, shape, h, first, xi, m):
    """An exchange of two axes reverses cyclic order in the last tie break.

    Record its effect both on individual entries and, for the sphere, on the
    bilinear constitutive test with exact electric link means.
    """
    a, b, _, _ = rotated(material(case), shape, h, first, (1, 0, 2))
    result = dict(inverse=float(abs(a - xi).max()), forward=float(abs(b - m).max()))
    if case["body"]["kind"] == "sphere":
        from constitutive_check import lifts

        e, _ = lifts(shape, h, first, case["body"], case["eps"])
        result["field_form"] = float(np.linalg.norm(h**3 * (e.T @ ((m - b) @ e)), 2))
    return result


def geometry_checks(example):
    """Exercise changes of axes, the symmetric sphere and unequal semiaxes."""
    results = {}
    for name in ("prism", "slab", "cylinder", "sphere", "centered", "ellipsoid"):
        thin = name in ("prism", "slab", "cylinder")
        case = json.loads(example)
        if name == "slab":
            case["body"] = dict(kind="slab", left=-0.2377, right=0.2623)
        if name == "cylinder" or not thin:
            case["body"] = dict(
                kind="cylinder" if thin else "sphere",
                center=[0.0123, -0.0167, 0.0079],
                radius=0.25,
            )
        if not thin:
            case.update(box=[1.0, 1.0, 1.0], cells_per_unit=48)
        if name == "centered":
            case["body"]["center"] = [0.0, 0.0, 0.0]
        if name == "ellipsoid":
            case["body"].update(kind="ellipsoid", radius=[0.285, 0.26, 0.207])
        results[name] = permute(case)
    return results


def surfaces():
    """Include a plane on a cell face, a diagonal through centers and an unresolved inclusion."""
    shape = (32, 32, 8)

    def planes(p):
        return np.where(abs((p[:, 0] + p[:, 1] + 16) % 32 - 16) < 8, 11.7, 1.0)

    def slab(p):
        return np.where(abs(p[:, 0] - 16) < 8.5, 11.7, 1.0)

    results = {}
    for name, query in (("diagonal", planes), ("aligned", slab)):
        values, media = phases(query, shape)
        results[name] = {}
        maps(query, values, media, 42, results[name])
    try:
        phases(
            lambda p: np.where(np.linalg.norm(p - [16, 16, 4], axis=1) < 0.7, 2.13, 1.0), shape
        )
    except ValueError as problem:
        results["unresolved"] = str(problem)
        return results
    raise AssertionError("Accepted an unresolved inclusion")


def charge(binary, case, output):
    """Force nonzero charge and exercise both potentials with the stock coefficients."""
    case["source"].update(longitudinal=True, center_x=-0.15)
    case["receivers"].append(
        dict(name="source_Ex", component="Ex", low=[59, 0, 4], high=[59, 31, 4])
    )
    config = output / "charged.json"
    config.write_text(json.dumps(case) + "\n")
    for mode in ["stock", "harmonic", "general"]:
        run(binary, config, mode, output / (mode + ".npz"), 4)
    with np.load(output / "stock.npz") as a, np.load(output / "harmonic.npz") as b:
        peak = max(float(abs(a[key]).max()) for key in a.files if key != "metadata")
        delta = max(float(abs(a[key] - b[key]).max()) for key in a.files if key != "metadata")
    if peak <= 1.0e-8 or delta > 1.0e-10 * peak:
        raise AssertionError((peak, delta))
    return dict(peak=peak, relative=delta / peak)


def stability(binary, case, output):
    """Run just below the vacuum bound. Then require refusal beyond that bound."""
    case.update(courant=0.99 / np.sqrt(3), steps=2048, record=list(range(1, 2049)))
    config = output / "near.json"
    config.write_text(json.dumps(case) + "\n")
    run(binary, config, "general", output / "near.npz", 4)
    with np.load(output / "near.npz") as data:
        info = json.loads(str(data["metadata"]))
        info["first_peak"] = float(abs(data["left_Ey"][:256]).max())
        info["last_peak"] = float(abs(data["left_Ey"][-256:]).max())
    case.update(courant=1.001 / np.sqrt(3))
    config = output / "above.json"
    config.write_text(json.dumps(case) + "\n")
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / "material.bin"
        prepare(file, material(case), *grid(case))
        result = subprocess.run(
            [binary, config, file, "prepared", Path(temp) / "invalid"],
            capture_output=True,
            text=True,
            env=dict(os.environ, OMP_NUM_THREADS="2"),
        )
    if not result.returncode or "outside the certified interval" not in result.stderr:
        raise AssertionError("Did not refuse the step at setup")
    info["refusal"] = "outside the certified interval"
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    case = Path(__file__).with_name("prism.json").read_text()
    report = dict(geometry=geometry_checks(case), ties=surfaces())
    report["charge"] = charge(args.binary, json.loads(case), args.output)
    report["step"] = stability(args.binary, json.loads(case), args.output)
    (args.output / "checks.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
