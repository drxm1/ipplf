#!/usr/bin/env python3
r"""Meep 1.36.0 run of one case of the comparison of the O1-VS interface rules with Meep.

    env -u PYTHONPATH OMP_NUM_THREADS=1 <meep environment>/bin/python3 -B against_meep.py <case>.json <output>.h5 [IPPL.npz ...]

The input JSON gives a periodic box, a
body, a current \f$J_y = g(x - x_s)\,s(t)\f$ that does not depend on y and z, and lines of native
samples. Meep starts from zero fields. Its settings are the defaults of the release, with the
time step \f$\tau = 0.5\,h\f$ of the case.

Time. The physical time is \f$t = t_\mathrm{Meep} - \tau/2\f$: Meep takes the current of the
step from n to n+1 at the Meep time \f$(n + \tfrac12)\tau\f$ [meep2026StepSrc, lines 94 to 98],
and the time function passed to Meep is \f$s(t_\mathrm{Meep} - \tau/2)\f$. The row of the record
n of an electric receiver is the stored E after n steps, \f$E^{n-1/2}\f$. The row of a magnetic
receiver is the stored H after n+1 steps, \f$B^n\f$.

Place. The index (i, j, k) of a receiver names the sample at \f$(i + a,\, j + b,\, k + c)\,h\f$
from the low corner of the box, with the staggering (a, b, c) of the component
[meep136YeeLattice]. Each row holds the samples of the index box from `low` to `high`, both
ends included, in C order. The values are the stored samples, read with `get_field_point` at
the places of the samples.

Bodies. Slab, cylinder and sphere are the objects of Meep. The triangle is one dielectric block
and one vacuum block beyond each side, because `mp.Prism` counts a band outside each side as
inside [libctl471GeomSrc, intersect_line_with_segment]. Meep stores the tensor of one flat interface in a cell that one side
cuts, and no averaged value in a cell near a vertex that holds both vacuum blocks.
"""

import itertools
import json
import math
import sys
import time

import h5py
import meep as mp
import numpy as np

## The place of a sample of each component in its cell, in units of h [meep136YeeLattice].
STAGGER = {
    "Ex": (0.5, 0.0, 0.0),
    "Ey": (0.0, 0.5, 0.0),
    "Ez": (0.0, 0.0, 0.5),
    "Hx": (0.0, 0.5, 0.5),
    "Hy": (0.5, 0.0, 0.5),
    "Hz": (0.5, 0.5, 0.0),
}
## The number of cells by which the source volume is wider than the support of the profile.
SOURCE_MARGIN_CELLS = 8


def profile(offset, half_width):
    r"""The profile g of the current against the distance from its center:
    \f$\cos^4(\pi\,\mathrm{offset}/(2w))\f$ inside the half width w, zero outside."""
    if abs(offset) >= half_width:
        return 0.0
    return math.cos(0.5 * math.pi * offset / half_width) ** 4


def pulse(physical_time, source):
    r"""The time function \f$s = -u\,e^{-u^2/2}\f$ with \f$u = (t - t_0)/t_w\f$."""
    u = (physical_time - source["pulse_center"]) / source["pulse_width"]
    return -u * math.exp(-0.5 * u * u)


def sides(vertices):
    """The sides of a polygon as (start, end, unit normal that points out of the polygon)."""
    following = np.roll(vertices, -1, axis=0)
    turn = np.sign(np.sum(vertices[:, 0] * following[:, 1] - following[:, 0] * vertices[:, 1]))
    for a, b in zip(vertices, following):
        along = (b - a) / np.linalg.norm(b - a)
        yield a, b, turn * np.array([along[1], -along[0]])


def vacuum_block(a, b, normal, reach):
    """A vacuum block with one face in the side from a to b, on the outer side of it."""
    middle = 0.5 * (a + b) + 0.5 * reach * normal
    return mp.Block(
        center=mp.Vector3(float(middle[0]), float(middle[1])),
        size=mp.Vector3(2.0 * reach, reach, mp.inf),
        e1=mp.Vector3(float(-normal[1]), float(normal[0])),
        e2=mp.Vector3(float(normal[0]), float(normal[1])),
        e3=mp.Vector3(0, 0, 1),
        material=mp.vacuum,
    )


def triangle_blocks(body, material):
    """The polygon with straight sides along z: a dielectric block around it, then one vacuum
    block beyond each side. A later object has precedence in Meep."""
    vertices = np.array(body["vertices"], dtype=float)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center, extent = 0.5 * (low + high), high - low + 0.2
    objects = [
        mp.Block(
            center=mp.Vector3(float(center[0]), float(center[1])),
            size=mp.Vector3(float(extent[0]), float(extent[1]), mp.inf),
            material=material,
        )
    ]
    reach = 4.0 * float(np.linalg.norm(extent))
    return objects + [vacuum_block(a, b, normal, reach) for a, b, normal in sides(vertices)]


def geometry(case):
    """The objects of Meep for the body of the case. Coordinates refer to the box center."""
    body, material = case["body"], mp.Medium(epsilon=case["eps"])
    kind = body["kind"]
    if kind == "vacuum":
        return []
    if kind == "slab":
        middle, width = 0.5 * (body["left"] + body["right"]), body["right"] - body["left"]
        return [
            mp.Block(
                center=mp.Vector3(middle),
                size=mp.Vector3(width, mp.inf, mp.inf),
                material=material,
            )
        ]
    if kind == "prism":
        return triangle_blocks(body, material)
    center = mp.Vector3(*body["center"])
    if kind == "cylinder":
        return [
            mp.Cylinder(
                radius=body["radius"],
                height=mp.inf,
                axis=mp.Vector3(0, 0, 1),
                center=mp.Vector3(center.x, center.y),
                material=material,
            )
        ]
    if kind == "ellipsoid":
        size = mp.Vector3(*(2 * r for r in body["radius"]))
        return [mp.Ellipsoid(center=center, size=size, material=material)]
    if kind == "sphere":
        return [mp.Sphere(radius=body["radius"], center=center, material=material)]
    raise ValueError("unknown body " + kind)


def current(case, time_step):
    """The current of the case as a source of Meep, with the clock of the module text."""
    source, h = case["source"], 1.0 / case["cells_per_unit"]
    width = 2.0 * source["half_width"] + SOURCE_MARGIN_CELLS * h
    function = mp.CustomSource(
        src_func=lambda t: pulse(t - 0.5 * time_step, source), end_time=1e20
    )
    return mp.Source(
        function,
        component=mp.Ey,
        center=mp.Vector3(source["center_x"]),
        size=mp.Vector3(width, case["box"][1], case["box"][2]),
        amp_func=lambda p: profile(p.x, source["half_width"]),
    )


def simulation(case):
    """Meep for the case, with periodic faces of the box and with the bodies not repeated: every
    body lies inside the box or is infinite along a periodic direction."""
    time_step = case["courant"] / case["cells_per_unit"]
    sim = mp.Simulation(
        cell_size=mp.Vector3(*case["box"]),
        resolution=case["cells_per_unit"],
        geometry=geometry(case),
        sources=[current(case, time_step)],
        k_point=mp.Vector3(),
        Courant=case["courant"],
        ensure_periodicity=False,
    )
    sim.init_sim()
    assert abs(sim.fields.dt - time_step) < 1e-15 * time_step, "unexpected time step of Meep"
    return sim


def cell_counts(case):
    """The number of cells of the box along each axis, which must be even: the nodes of Meep are
    the multiples of h, and only then the faces of the box are planes of nodes."""
    counts = [round(length * case["cells_per_unit"]) for length in case["box"]]
    for count, length in zip(counts, case["box"]):
        assert abs(count - length * case["cells_per_unit"]) < 1e-9 and count % 2 == 0, counts
    return counts


def receiver_places(case, receiver):
    """The places of the samples of a receiver, relative to the box center, in C order."""
    h, counts = 1.0 / case["cells_per_unit"], cell_counts(case)
    ranges = [range(low, high + 1) for low, high in zip(receiver["low"], receiver["high"])]
    stagger = STAGGER[receiver["component"]]
    return np.array(
        [
            [(index[d] + stagger[d] - 0.5 * counts[d]) * h for d in range(3)]
            for index in itertools.product(*ranges)
        ]
    )


def read(sim, receiver, places):
    """The stored samples of the component of a receiver at its places."""
    component = getattr(mp, receiver["component"])
    return [sim.get_field_point(component, mp.Vector3(*place)).real for place in places]


def record_step(sim, case, places, data, steps_done):
    """Write the rows that the state after the given number of steps holds: the record
    `steps_done` of the electric receivers, the record `steps_done - 1` of the magnetic ones."""
    rows = {record: row for row, record in enumerate(case["record"])}
    for receiver in case["receivers"]:
        magnetic = receiver["component"].startswith("H")
        row = rows.get(steps_done - 1 if magnetic else steps_done)
        if row is not None:
            data[receiver["name"]][row] = read(sim, receiver, places[receiver["name"]])


def run(case):
    """Run Meep one step past the last record and return the rows of all receivers, with the
    places of their samples and the two wall times in seconds."""
    start = time.perf_counter()
    sim = simulation(case)
    places = {r["name"]: receiver_places(case, r) for r in case["receivers"]}
    data = {name: np.full((len(case["record"]), len(p)), np.nan) for name, p in places.items()}
    started = time.perf_counter()
    for steps_done in range(1, max(case["record"]) + 2):
        sim.fields.step()
        record_step(sim, case, places, data, steps_done)
    seconds = {"setup_seconds": started - start, "step_seconds": time.perf_counter() - started}
    return sim, data, places, seconds


def save(path, case, sim, data, places, seconds):
    """Write one dataset per receiver, of shape (records, samples), with its places and times."""
    with h5py.File(path, "w") as file:
        file.attrs.update(
            case=json.dumps(case),
            meep=mp.__version__,
            time_step=sim.fields.dt,
            spacing=1.0 / case["cells_per_unit"],
            eps_averaging=sim.eps_averaging,
            subpixel_tol=sim.subpixel_tol,
            subpixel_maxeval=sim.subpixel_maxeval,
            **seconds
        )
        for receiver in case["receivers"]:
            name, magnetic = receiver["name"], receiver["component"].startswith("H")
            dataset = file.create_dataset(name, data=data[name])
            shift = 0.0 if magnetic else -0.5
            dataset.attrs.update(
                component=receiver["component"],
                places=places[name],
                times=(np.array(case["record"]) + shift) * sim.fields.dt,
            )


def main(case_path, output_path):
    """Run one case and save it. A value that is not finite stops the run without output."""
    mp.verbosity(0)
    with open(case_path) as file:
        case = json.load(file)
    if case["source"].get("longitudinal", False):
        raise ValueError("Meep comparison expects a transverse source")
    sim, data, places, seconds = run(case)
    for name, rows in data.items():
        assert np.all(np.isfinite(rows)), "receiver " + name + " holds a value that is not finite"
    save(output_path, case, sim, data, places, seconds)
    largest = {name: float(np.max(np.abs(rows))) for name, rows in data.items()}
    print(json.dumps({"case": case_path, **seconds, "largest": largest}))
    for file in sys.argv[3:]:
        compare(file, data, sim.fields.dt, case)


def compare(file, measured, dt, case):
    """Compare native samples after checking the clock, mesh and source."""
    with np.load(file) as ippl:
        info = json.loads(str(ippl["metadata"]))
        if info["case"] != case or abs(info["dt"] - dt) > 1.0e-14:
            raise ValueError("Mismatched IPPL case or step")
        for name, y in measured.items():
            if ippl[name].shape != y.shape:
                raise ValueError("Mismatched receiver arrays")
        difference = {k: float(abs(ippl[k] - v).max()) for k, v in measured.items()}
        peak = max(float(abs(y).max()) for y in measured.values())
        if not peak > 0:
            raise ValueError("No signal at the receivers")
        relative = max(difference.values()) / peak
        print(json.dumps(dict(file=file, peak_difference=difference, relative=relative)))
        if case["body"]["kind"] == "vacuum" and relative > 1.0e-12:
            raise ValueError("Vacuum agreement check failed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
