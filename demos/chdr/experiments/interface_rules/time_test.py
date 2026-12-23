"""Run the independent charged solution in the periodic IPPL solver."""

from pathlib import Path
import argparse
import json
import os
import subprocess
import tempfile
import numpy as np

from prepare import prepare, gradient, maps, phases
from interface_geometry import centers
from constitutive_check import defects


def configuration(n, eps):
    """Specify a smooth periodic dielectric with no distinguished coordinate axis."""
    body = dict(kind="cosine", center=[0.019, -0.014, 0.011], amplitude=[1.0, 0.9, 0.8])
    return dict(
        box=[1.0, 1.0, 1.0], cells_per_unit=n, body=body, eps=eps, courant=0.5, steps=2 * n
    )


def run(binary, folder, n, eps):
    """Use the same sampled material in the prepared and the stock update."""
    case = configuration(n, eps)
    stem = f"pulse_{eps:g}_{n}"
    config = folder / (stem + ".json")
    config.write_text(json.dumps(case) + "\n")
    body = case["body"]

    def epsilon(x):
        field = 1.6 - np.cos(2 * np.pi * (x - body["center"])) @ np.array(body["amplitude"])
        return np.where(field < 0, eps, 1.0)

    with tempfile.TemporaryDirectory(dir=folder) as temp:
        table = Path(temp) / "material.bin"
        details = prepare(table, epsilon, (n,) * 3, 1 / n, np.full(3, -0.5))
        (folder / (stem + "_setup.json")).write_text(json.dumps(details, indent=1) + "\n")
        for rule in ("prepared", "stock"):
            print(stem, rule, flush=True)
            path = folder / (stem + "_" + rule + ".json")
            subprocess.run(
                [binary, config, table, rule, path],
                check=True,
                env=dict(
                    os.environ, OMP_NUM_THREADS="8", OMP_PROC_BIND="spread", OMP_PLACES="cores"
                ),
            )


def time_defect(case):
    """Check the charge problem with the exact inputs to its discrete source.

    Use the same forward gradient as in the sparse update. The prescribed
    displacement here is the gradient used in the numerical current. Its
    difference from the continuum area mean is of second order.
    """
    n = case["cells_per_unit"]
    shape = (n,) * 3
    body = case["body"]

    def level(x):
        return 1.6 - np.cos(2 * np.pi * (x / n - 0.5 - body["center"])) @ np.array(
            body["amplitude"]
        )

    def query(p):
        return np.where(level(p % shape) < 0, case["eps"], 1.0)

    values, media = phases(query, shape)
    info = {}
    xi, m, _ = maps(query, values, media, 42, info)
    f = level(centers(shape))[:, None]
    g = gradient(shape) * n
    d = g @ f
    e = g @ (f / values.reshape(-1, 1))
    r = m @ e - d
    return dict(
        n=n,
        eps=case["eps"],
        setup=info,
        energy=float(np.linalg.norm(r) / n**1.5),
        peak=float(abs(r).max()),
        **defects(e, d, xi, m, 1 / n),
    )


def diagnose(paths, output):
    """Write all additional checks without changing the archived time measurements."""
    rows = []
    for path in paths:
        row = time_defect(json.loads(path.read_text()))
        print(path.name, row["variation"], row["energy"], row["enclosure"], flush=True)
        rows.append(row)
        output.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--followup", action="store_true", help="Double the two first unflagged grids"
    )
    parser.add_argument(
        "--defects",
        nargs="+",
        type=Path,
        help="Measure only the material defect on these case inputs",
    )
    args = parser.parse_args()
    if args.defects:
        diagnose(args.defects, args.folder)
        return
    args.folder.mkdir(exist_ok=True, parents=True)
    for n in ((112, 144) if args.followup else (40, 56, 72, 88)):
        for eps in (3.5, 10.0):
            run(args.binary, args.folder, n, eps)


if __name__ == "__main__":
    main()
