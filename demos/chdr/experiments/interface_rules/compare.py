"""Prepare periodic interface coefficients, advance IPPL, and keep the native samples."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np

import prepare


def material(case):
    """Return only the relative permittivity at the requested physical points."""
    body = case["body"]
    kind = body["kind"]

    def epsilon(points):
        if kind == "vacuum":
            return np.ones(len(points))
        if kind == "slab":
            inside = (points[:, 0] >= body["left"]) & (points[:, 0] <= body["right"])
        elif kind == "prism":
            v = np.array(body["vertices"])
            inside = np.ones(len(points), bool)
            for a, b in zip(v, np.roll(v, -1, axis=0)):
                inside &= (b[0] - a[0]) * (points[:, 1] - a[1]) >= (b[1] - a[1]) * (
                    points[:, 0] - a[0]
                )
        elif kind in ("sphere", "cylinder", "ellipsoid"):
            delta = points - np.array(body["center"])
            if kind == "cylinder":
                delta = delta[:, :2]
            inside = ((delta / np.asarray(body["radius"])) ** 2).sum(axis=1) <= 1.0
        else:
            raise ValueError("Unrecognized geometry")
        return np.where(inside, case["eps"], 1.0)

    return epsilon


def grid(case):
    """The central scalar sample is at the origin in both runs."""
    n = case["cells_per_unit"]
    shape = np.rint(np.array(case["box"]) * n).astype(int)
    if np.any(shape % 2):
        raise ValueError("Use even mesh sizes")
    return tuple(map(int, shape)), 1 / n, -shape / (2 * n)


def setup(file, case, rule):
    """Keep all knowledge of the analytic examples in the comparison program."""
    shape, h, first = grid(case)
    eps = material(case)
    if rule == "plane":
        from plane_control import limited

        return limited(file, case, eps, shape, h, first)
    if rule == "stock":
        from interface_geometry import centers

        values = eps(first + h * centers(shape)).reshape(shape)
        return prepare.save(file, values, 1.0, np.empty(0, int), prepare.sp.csr_matrix((0, 0)))
    info = prepare.prepare(file, eps, shape, h, first, control=rule == "harmonic")
    if case["body"]["kind"] != "vacuum" and case["eps"] != 1 and len(info["media"]) != 2:
        raise ValueError("The specified body is absent from the samples or fills the entire box")
    return info


def record(file, case, details, result):
    """Split the records of the solver by receiver, without field interpolation."""
    columns = np.fromfile(file).reshape(case["steps"], -1)
    data = {}
    for item in case["receivers"]:
        size = int(np.prod(1 + np.subtract(item["high"], item["low"])))
        data[item["name"]], columns = columns[:, :size], columns[:, size:]
    if columns.shape[1]:
        raise ValueError("Unexpected measurement width")
    data["metadata"] = json.dumps(
        dict(details, case=case, **json.loads(Path(str(file) + ".json").read_text()))
    )
    np.savez_compressed(result, **data)


def run(binary, config, rule, result, threads):
    """Time setup separately from solve(), including geometry queries and row assembly."""
    case = json.loads(config.read_text())
    with tempfile.TemporaryDirectory(dir=result.parent) as temp:
        coeff = Path(temp) / "material.bin"
        output = Path(temp) / "samples.bin"
        start = time.perf_counter()
        details = setup(coeff, case, rule)
        details.update(
            rule=rule, setup_seconds=time.perf_counter() - start, bytes=coeff.stat().st_size
        )
        mode = "stock" if rule == "stock" else "prepared"
        env = dict(
            os.environ, OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="spread", OMP_PLACES="cores"
        )
        subprocess.run([binary, config, coeff, mode, output], check=True, env=env)
        record(output, case, details, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument(
        "--rules",
        nargs="+",
        choices=["general", "plane", "stock", "harmonic"],
        default=["general"],
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", action="store_true", help="Repeat completed calculations")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for config in args.configs:
        for rule in args.rules:
            dest = args.output / (config.stem + "_" + rule + ".npz")
            if args.repeat or not dest.exists():
                print(config.name, rule, flush=True)
                run(args.binary, config, rule, dest, args.threads)


if __name__ == "__main__":
    main()
