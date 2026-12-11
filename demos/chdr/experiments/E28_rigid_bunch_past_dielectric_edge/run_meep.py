#!/usr/bin/env python3
r"""The Meep run of E28.typ, section "Meep run": the bunch of E28 passes the edge of the
dielectric in Meep [oskooi2010meep], and the script saves the field of Meep at the time T.

    mpiexec -n N python3 run_meep.py --level R --output DIRECTORY RUN [RUN ...]

Each RUN is the output folder of a run of chdr-experiment-e28, and its name is the name <input>
of the run. Its run.json gives the bunch and T, and its snapshot.csv the places of the samples.
All runs must have the same bunch, the same dielectric and the same T. The script writes into
DIRECTORY: meep_r<R>_<input>.csv for each RUN (the rows of its snapshot.csv with the values of
Meep), meep_r<R>_planes.h5 (the six components on the planes of planes.bin) and, for R = 4,
meep_r4_field.h5 (the six components in the whole box). Rank zero writes every file. An error on
one rank ends all ranks.

Meep has the units \f$c = \varepsilon_0 = \mu_0 = 1\f$ [oskooi2010meep, Section 1]. With 1 mm as
the unit of length these are the normalized units of the solver, so no value needs a factor, and
\f$\mathbf B = \mathbf H\f$ in the vacuum and in the dielectric.
"""
import argparse
import contextlib
import csv
import json
import math
import sys
import time
import traceback
from dataclasses import astuple, dataclass
from pathlib import Path

import h5py
import meep as mp
import numpy as np

## The box of E28 in mm, as (lower, upper) along x, y and z (E28.typ, section "bunch,
## dielectric and box").
BOX = ((-84.0, 80.0), (-64.0, 64.0), (-25.0, 78.0))
## The dielectric fills \f$x \le 0\f$, \f$z \ge z_\mathrm M\f$ (mm), also in the absorbing layer.
ENTRY_Z = 24.0
## The thickness in mm of the perfectly matched layer outside every face of the box.
PML_THICKNESS = 4.0
## \f$S = T r/N\f$ with the smallest N that keeps S below this bound. The bound lies just below
## the limit \f$n_\mathrm{min}/\sqrt 3\f$ of Meep for stability in three dimensions, with the
## smallest refractive index \f$n_\mathrm{min} = 1\f$ [meep2026PythonInterface, `Courant`].
COURANT_BOUND = 0.57
## The window W of the start is one up to this number of \f$\sigma_z\f$ from the bunch.
WINDOW_INNER_SIGMAS = 6.0
## The window W of the start is zero from this distance in mm from the bunch on.
WINDOW_OUTER = 24.0
## The layers of planes.bin: the axis across each layer and the place of its lower face in mm.
PLANE_LAYERS = (("y", 0.0), ("y", 4.0), ("y", 8.0), ("y", 16.0), ("y", 32.0), ("x", -8.0),
                ("x", -2.0), ("x", 1.0), ("z", 36.0), ("z", 48.0), ("z", 60.0))
## The levels r that also save the whole box.
WHOLE_BOX_LEVELS = (4,)
## The six components of the h5 files. \f$\mathbf B = \mathbf H\f$ in the units of Meep.
FIELD_COMPONENTS = (("Ex", mp.Ex), ("Ey", mp.Ey), ("Ez", mp.Ez),
                    ("Bx", mp.Hx), ("By", mp.Hy), ("Bz", mp.Hz))
## The description of the values in the h5 files.
H5_VALUES = ("32-bit; B is H of Meep; get_array of Meep interpolates the values linearly from "
             "the Yee points to the places x_mm, y_mm, z_mm")
## The components of snapshot.csv and the components of Meep that give their values.
SAMPLED_COMPONENTS = {"Ex": mp.Ex, "Ez": mp.Ez, "By": mp.Hy}
## The source of one plane covers this number of \f$\sigma_\perp\f$ along x and along y.
SOURCE_WIDTH_SIGMAS = 12.0
## The integral over s of the potential runs over this range, in \f$\mathrm{mm}^2\f$.
S_RANGE = (1e-14, 1e14)
## The number of Gauss-Legendre nodes in \f$\ln s\f$.
S_NODES = 600
## The steps of the table of the start in \f$u = \ln(1 + r/\sigma_\perp)\f$ and in
## \f$\zeta\f$ (mm).
TABLE_STEP_U = 0.01
TABLE_STEP_ZETA = 0.025
## The wall time at the start of the script, for log().
START = time.perf_counter()


@dataclass(frozen=True)
class Setup:
    r"""The bunch, the dielectric and the end time of the runs, in the normalized units of the
    solver: the gap a of the track from the dielectric, \f$\gamma\f$, \f$\sigma_z\f$,
    \f$\sigma_\perp\f$, the charge Q, \f$\varepsilon_r\f$ of the dielectric and T."""
    gap: float
    gamma: float
    sigma_z: float
    sigma_perp: float
    charge: float
    epsilon_r: float
    end_time: float

    @property
    def beta(self):
        r"""\f$\beta = \sqrt{(\gamma - 1)(\gamma + 1)}/\gamma\f$, as the solver computes it."""
        return math.sqrt(self.gamma - 1.0) * math.sqrt(self.gamma + 1.0) / self.gamma


def read_setup(run):
    """The setup of a run from its run.json; the charge in units of the charge scale. Refuse a
    run that did not complete or does not have the normalized units with 1 mm as length."""
    with open(Path(run) / "run.json") as file:
        record = json.load(file)
    effective, bunch = record["effective"], record["effective"]["bunch"]
    if (record["status"] != "completed" or effective["value_system"] != "normalized"
            or not math.isclose(effective["units"]["length_m"], 1e-3)):
        raise ValueError(f"{run}: not a completed run in normalized units with 1 mm as length")
    return Setup(gap=bunch["a"], gamma=bunch["gamma"], sigma_z=bunch["sigma_z"],
                 sigma_perp=bunch["sigma_perp"],
                 charge=bunch["charge_C"] / record["output_factors"]["charge"],
                 epsilon_r=effective["epsilon_r"], end_time=effective["run"]["end_time"])


def common_setup(runs):
    """The setup of all runs; refuse runs whose setups differ."""
    setups = [read_setup(run) for run in runs]
    for other in setups[1:]:
        if not all(math.isclose(x, y, rel_tol=1e-12)
                   for x, y in zip(astuple(setups[0]), astuple(other))):
            raise ValueError("All runs need the same bunch, the same epsilon_r and the same T")
    return setups[0]


def s_quadrature(nodes, s_range):
    r"""Nodes and weights for \f$\int_0^\infty f(s)\,ds\f$: the Gauss-Legendre rule in
    \f$\ln s\f$ on s_range, with the factor \f$ds = s\,d(\ln s)\f$ in the weights."""
    points, weights = np.polynomial.legendre.leggauss(nodes)
    low, high = math.log(s_range[0]), math.log(s_range[1])
    s = np.exp(0.5 * (high - low) * points + 0.5 * (high + low))
    return s, 0.5 * (high - low) * weights * s


def field_factors(setup, r, zeta, nodes=S_NODES, s_range=S_RANGE):
    r"""\f$F = E_r/r\f$ and \f$G = E_z/\zeta\f$ of the bunch in the unbounded vacuum on the grid
    of the arrays r (distance from the track) and zeta (\f$z - \beta t\f$).

    The potential is \f$\phi = Q\int_0^\infty T_s N_s\,ds\f$ with
    \f$T_s = e^{-r^2/(2v_\perp)}/(2\pi v_\perp)\f$, \f$N_s = e^{-\zeta^2/(2v_z)}/\sqrt{2\pi v_z}\f$,
    \f$v_\perp = \sigma_\perp^2 + 2s\f$ and \f$v_z = \sigma_z^2 + 2s/\gamma^2\f$
    (E28.typ, Eq. (E28-continuum-potential)). \f$E_r = -\partial_r\phi\f$ and
    \f$E_z = -\gamma^{-2}\partial_\zeta\phi\f$ (E24.typ, Eq. (E24-reference-fields)) then give
    \f$F = Q\int_0^\infty T_s N_s/v_\perp\,ds\f$ and
    \f$G = \gamma^{-2}Q\int_0^\infty T_s N_s/v_z\,ds\f$ (deduction).
    """
    F, G = np.zeros((r.size, zeta.size)), np.zeros((r.size, zeta.size))
    for s, weight in zip(*s_quadrature(nodes, s_range)):
        transverse_variance = setup.sigma_perp**2 + 2.0 * s
        longitudinal_variance = setup.sigma_z**2 + 2.0 * s / setup.gamma**2
        transverse = (np.exp(-r**2 / (2.0 * transverse_variance))
                      / (2.0 * math.pi * transverse_variance))
        longitudinal = (np.exp(-zeta**2 / (2.0 * longitudinal_variance))
                        / math.sqrt(2.0 * math.pi * longitudinal_variance))
        product = weight * np.outer(transverse, longitudinal)
        F += product / transverse_variance
        G += product / longitudinal_variance
    return setup.charge * F, setup.charge * G / setup.gamma**2


class FieldTable:
    r"""F and G of field_factors() on a table in \f$u = \ln(1 + r/\sigma_\perp)\f$ and
    \f$\zeta\f$, with bilinear interpolation in both.

    The step in u gives \f$\Delta r \approx \sigma_\perp\Delta u\f$ near the track and
    \f$\Delta r \approx r\Delta u\f$ far from it, where F falls as \f$r^{-2}\f$. The table covers
    \f$|\zeta| \le\f$ WINDOW_OUTER, because the start is zero beyond, and each axis has one entry
    more than the interpolation needs. require_table() measures the error of the interpolation.
    The table is held in Python lists, because Meep calls factors() once for every point of the
    grid.
    """

    def __init__(self, setup, radius):
        self.scale = setup.sigma_perp
        u = np.arange(0.0, math.log1p(radius / self.scale) + 2.0 * TABLE_STEP_U, TABLE_STEP_U)
        zeta = np.arange(-WINDOW_OUTER, WINDOW_OUTER + 1.5 * TABLE_STEP_ZETA, TABLE_STEP_ZETA)
        F, G = field_factors(setup, self.scale * np.expm1(u), zeta)
        self.F, self.G = F.tolist(), G.tolist()

    def factors(self, r, zeta):
        r"""F and G at the distance r from the track and at \f$|\zeta| <\f$ WINDOW_OUTER."""
        fu = math.log1p(r / self.scale) / TABLE_STEP_U
        fz = (zeta + WINDOW_OUTER) / TABLE_STEP_ZETA
        i, k = int(fu), int(fz)
        a, b = fu - i, fz - k
        F0, F1, G0, G1 = self.F[i], self.F[i + 1], self.G[i], self.G[i + 1]
        f = (1 - a) * ((1 - b) * F0[k] + b * F0[k + 1]) + a * ((1 - b) * F1[k] + b * F1[k + 1])
        g = (1 - a) * ((1 - b) * G0[k] + b * G0[k + 1]) + a * ((1 - b) * G1[k] + b * G1[k + 1])
        return f, g


def local_deviation(values, reference, peak_column):
    r"""The largest difference of values from reference on the grid of field_factors(), each
    divided by the largest |reference| at the same distance from the track, which lies in the
    column peak_column (\f$\zeta = 0\f$)."""
    return np.max(np.abs(values - reference) / np.abs(reference[:, [peak_column]]))


def require_quadrature(setup, radius):
    r"""Refuse S_NODES and S_RANGE if 1.5 S_NODES nodes on a range \f$10^4\f$ times wider at both
    ends change F or G by more than \f$10^{-10}\f$ of their largest value at the same distance
    from the track, between the track and the distance radius, for
    \f$|\zeta| \le\f$ WINDOW_OUTER."""
    r = np.geomspace(1e-3, radius, 40)
    zeta = np.append(np.linspace(-WINDOW_OUTER, WINDOW_OUTER, 41), 0.0)
    wide = (S_RANGE[0] * 1e-4, S_RANGE[1] * 1e4)
    deviation = max(local_deviation(coarse, fine, -1)
                    for coarse, fine in zip(field_factors(setup, r, zeta),
                                            field_factors(setup, r, zeta, S_NODES * 3 // 2,
                                                          wide)))
    if deviation > 1e-10:
        raise RuntimeError(f"The s-integral of the start is not converged: {deviation:.1e}")
    log(f"s-integral: largest change {deviation:.1e} with more nodes on a wider range")


def bunch_density(setup, r, zeta):
    r"""\f$\rho = Q\,e^{-r^2/(2\sigma_\perp^2)}/(2\pi\sigma_\perp^2)
    \cdot e^{-\zeta^2/(2\sigma_z^2)}/(\sqrt{2\pi}\sigma_z)\f$ (E25.typ, Eq. (E25-bunch))."""
    return (setup.charge * math.exp(-r**2 / (2.0 * setup.sigma_perp**2))
            / (2.0 * math.pi * setup.sigma_perp**2)
            * math.exp(-zeta**2 / (2.0 * setup.sigma_z**2))
            / (math.sqrt(2.0 * math.pi) * setup.sigma_z))


def law_residuals(setup, r, zeta):
    r"""Gauss's law \f$\nabla\cdot\mathbf E - \rho\f$, Faraday's law
    \f$\partial_r E_z - \gamma^{-2}\partial_\zeta E_r\f$ and \f$\partial_r E_z\f$ of
    field_factors() at one point, with central differences of the width
    \f$\delta = 2\cdot 10^{-3}\sigma_\perp\f$. The second law holds for every field of
    Eq. (E24-reference-fields) of E24.typ that depends on r and \f$\zeta\f$ only (deduction:
    \f$\partial_r E_z = -\gamma^{-2}\partial_r\partial_\zeta\phi = \gamma^{-2}\partial_\zeta
    E_r\f$). It checks G against F, because \f$\partial_\zeta E_z\f$ in Gauss's law is smaller
    than \f$\rho\f$ by the factor \f$\gamma^{-2}\f$."""
    step = 2e-3 * setup.sigma_perp
    radii, zetas = r + step * np.array([-1.0, 0.0, 1.0]), zeta + step * np.array([-1.0, 0.0, 1.0])
    F, G = field_factors(setup, radii, zetas)
    divergence = ((radii[2]**2 * F[2, 1] - radii[0]**2 * F[0, 1]) / r
                  + zetas[2] * G[1, 2] - zetas[0] * G[1, 0]) / (2.0 * step)
    radial_ez = zeta * (G[2, 1] - G[0, 1]) / (2.0 * step)
    longitudinal_er = r * (F[1, 2] - F[1, 0]) / (2.0 * step)
    return (divergence - bunch_density(setup, r, zeta),
            radial_ez - longitudinal_er / setup.gamma**2, radial_ez)


def require_field_laws(setup):
    r"""Refuse a start that violates Gauss's law by more than \f$10^{-5}\f$ of the largest
    \f$|\rho|\f$, or Faraday's law of law_residuals() by more than \f$10^{-4}\f$ of the largest
    \f$|\partial_r E_z|\f$, at twelve points near the bunch. Gauss's law checks the normalization
    and the sign of F, Faraday's law those of G. The central differences have an error of the
    order \f$(\delta/\sigma_\perp)^2 = 4\cdot 10^{-6}\f$."""
    residuals = np.array([law_residuals(setup, r, zeta)
                          for r in (0.2, 0.5, 1.0, 2.0) for zeta in (0.0, 1.5, 4.0)])
    gauss = np.abs(residuals[:, 0]).max() / abs(bunch_density(setup, 0.0, 0.0))
    faraday = np.abs(residuals[:, 1]).max() / np.abs(residuals[:, 2]).max()
    if gauss > 1e-5 or faraday > 1e-4:
        raise RuntimeError(f"The start violates Gauss's law ({gauss:.1e}) or Faraday's law "
                           f"({faraday:.1e})")
    log(f"start: Gauss's law to {gauss:.1e} of the density, Faraday's law to {faraday:.1e}")


def require_table(table, setup, radius):
    r"""Refuse a table whose interpolation differs from field_factors() by more than
    \f$10^{-3}\f$ of the largest |F| and |G| at the same distance from the track. The points are
    all pairs of 61 distances up to radius, most of them near the track, and 61 values of
    \f$\zeta\f$ up to WINDOW_OUTER. The bilinear interpolation has an error of about
    \f$(\Delta u)^2/2 = 5\cdot 10^{-5}\f$ of F where F falls as \f$r^{-2}\f$ (deduction). An
    entry shifted by one step changes F and G by about \f$\Delta u\f$ or
    \f$\Delta\zeta/\sigma_z\f$, that is, by \f$10^{-2}\f$."""
    generator = np.random.default_rng(28)
    radii = np.append(radius * generator.random(60)**2, radius)
    zetas = np.append(generator.uniform(-WINDOW_OUTER, WINDOW_OUTER, 59),
                      [math.nextafter(WINDOW_OUTER, 0.0), 0.0])
    values = np.array([[table.factors(r, zeta) for zeta in zetas] for r in radii])
    deviation = max(local_deviation(values[:, :, index], exact, -1)
                    for index, exact in enumerate(field_factors(setup, radii, zetas)))
    if deviation > 1e-3:
        raise RuntimeError(f"The table of the start has the error {deviation:.1e}")
    log(f"table of the start: largest error {deviation:.1e} of the local field factors")


def window(zeta, inner):
    r"""W of E28.typ, section "start": 1 for \f$|\zeta| \le\f$ inner,
    \f$\cos^2(\pi(|\zeta| - \mathrm{inner})/(2(\mathrm{outer} - \mathrm{inner})))\f$ up to
    WINDOW_OUTER and 0 beyond."""
    distance = abs(zeta)
    if distance <= inner:
        return 1.0
    if distance >= WINDOW_OUTER:
        return 0.0
    return math.cos(0.5 * math.pi * (distance - inner) / (WINDOW_OUTER - inner))**2


def start_coefficients(beta):
    r"""Each component of \f$\mathbf D\f$ and \f$\mathbf B\f$ of the start as
    \f$c_x F\,\Delta x + c_y F\,y + c_z G\zeta\f$, with \f$\Delta x = x - a\f$: \f$\mathbf D =
    \mathbf E\f$ in the vacuum, \f$B_x = -\beta E_y\f$, \f$B_y = \beta E_x\f$, \f$B_z = 0\f$
    (E24.typ, Eq. (E24-reference-fields))."""
    return {mp.Dx: (1.0, 0.0, 0.0), mp.Dy: (0.0, 1.0, 0.0), mp.Dz: (0.0, 0.0, 1.0),
            mp.Bx: (0.0, -beta, 0.0), mp.By: (beta, 0.0, 0.0)}


def start_function(table, setup, offset, coefficients, field_time):
    """The function for initialize_field: one component of the start at the time field_time,
    times W, at a point in the coordinates of Meep; offset is the physical place of their
    origin."""
    cx, cy, cz = coefficients
    shift = offset - mp.Vector3(setup.gap, 0.0, setup.beta * field_time)
    inner, factors = WINDOW_INNER_SIGMAS * setup.sigma_z, table.factors

    def value(point):
        zeta = point.z + shift.z
        if abs(zeta) >= WINDOW_OUTER:
            return 0j
        dx, dy = point.x + shift.x, point.y + shift.y
        f, g = factors(math.hypot(dx, dy), zeta)
        return complex(window(zeta, inner) * (f * (cx * dx + cy * dy) + cz * g * zeta))
    return value


def initialize_start(simulation, table, setup, offset):
    r"""Write \f$\mathbf D\f$ at t = 0 and \f$\mathbf B\f$ at \f$t = -S/(2r)\f$ with
    initialize_field, because Meep stores \f$\mathbf H\f$ half a step before \f$\mathbf E\f$
    [oskooi2010meep, Section 3]. Meep computes \f$\mathbf E\f$ and \f$\mathbf H\f$ from them."""
    simulation.init_sim()
    half_step = 0.5 * simulation.Courant / simulation.resolution
    for component, coefficients in start_coefficients(setup.beta).items():
        field_time = -half_step if component in (mp.Bx, mp.By) else 0.0
        simulation.initialize_field(component,
                                    start_function(table, setup, offset, coefficients, field_time))


def line_density(setup, z):
    r"""The time function of the source of the plane z: \f$\lambda(z - \beta t)\f$, the Gaussian
    of the width \f$\sigma_z\f$ with the unit integral."""
    norm = 1.0 / (math.sqrt(2.0 * math.pi) * setup.sigma_z)
    return lambda t: norm * math.exp(-(z - setup.beta * t)**2 / (2.0 * setup.sigma_z**2))


def transverse_profile(setup):
    r"""\f$e^{-((x-a)^2 + y^2)/(2\sigma_\perp^2)}/(2\pi\sigma_\perp^2)\f$ at a place relative to
    the center of the source."""
    variance = setup.sigma_perp**2
    return lambda p: math.exp(-(p.x**2 + p.y**2) / (2.0 * variance)) / (2.0 * math.pi * variance)


def bunch_sources(setup, level, offset):
    r"""One current source \f$J_z\f$ for each plane \f$z_k\f$ of \f$E_z\f$ samples in the box,
    with the amplitude \f$\beta Q/r\f$ (\f$1/r\f$ is the thickness of the layer of one plane),
    the time function line_density() and the profile transverse_profile() (E28.typ, section
    "Meep run"; the moving charge of [oskooi2010meep, Section 3, Fig. 5])."""
    width = SOURCE_WIDTH_SIGMAS * setup.sigma_perp
    low, high = BOX[2]
    places = [low + (k + 0.5) / level for k in range(round((high - low) * level))]
    return [mp.Source(mp.CustomSource(src_func=line_density(setup, z)), component=mp.Ez,
                      center=mp.Vector3(setup.gap - offset.x, 0.0, z - offset.z),
                      size=mp.Vector3(width, width, 0.0), amp_func=transverse_profile(setup),
                      amplitude=setup.beta * setup.charge / level)
            for z in places]


def dielectric(setup, offset):
    r"""The dielectric \f$x \le 0\f$, \f$z \ge z_\mathrm M\f$ as a block much larger than the cell,
    so that it continues through the absorbing layer. Meep smooths \f$\varepsilon\f$ at its
    interfaces [oskooi2010meep, Section 3]."""
    extent = 1000.0
    return [mp.Block(center=mp.Vector3(-0.5 * extent - offset.x, 0.0,
                                       ENTRY_Z + 0.5 * extent - offset.z),
                     size=mp.Vector3(extent, mp.inf, extent),
                     material=mp.Medium(epsilon=setup.epsilon_r))]


def make_simulation(setup, level):
    r"""The simulation of level r: the box with the absorbing layer, the mirror symmetry in y, the
    dielectric, the sources and \f$S = T r/N\f$ with \f$N = \lceil T r/\f$COURANT_BOUND\f$\rceil\f$,
    so that the step N has the time T. Returns it with the physical place of the origin of Meep
    (the center of the box) and N."""
    offset = mp.Vector3(*(0.5 * (low + high) for low, high in BOX))
    if offset.y != 0.0:
        raise ValueError("The mirror symmetry needs a box centered at y = 0")
    steps = math.ceil(setup.end_time * level / COURANT_BOUND)
    simulation = mp.Simulation(
        cell_size=mp.Vector3(*(high - low + 2.0 * PML_THICKNESS for low, high in BOX)),
        resolution=level, boundary_layers=[mp.PML(PML_THICKNESS)],
        sources=bunch_sources(setup, level, offset), geometry=dielectric(setup, offset),
        symmetries=[mp.Mirror(mp.Y)], Courant=setup.end_time * level / steps)
    return simulation, offset, steps


def track_distance(setup):
    """The largest distance in mm of a point of the cell from the track x = a, y = 0."""
    corners_x = (BOX[0][0] - PML_THICKNESS, BOX[0][1] + PML_THICKNESS)
    return math.hypot(max(abs(x - setup.gap) for x in corners_x),
                      max(abs(y) for y in BOX[1]) + PML_THICKNESS)


def sample_place(row, offset):
    """The place of a row of snapshot.csv in the coordinates of Meep; refuse a place outside the
    box."""
    place = [float(row[name]) for name in ("x_mm", "y_mm", "z_mm")]
    if not all(low <= value <= high for value, (low, high) in zip(place, BOX)):
        raise ValueError(f"The sample at {place} mm lies outside the box of Meep")
    return mp.Vector3(*place) - offset


def read_samples(runs):
    """The rows of snapshot.csv of each run, by the name of its folder. Refuse two runs with the
    same name, an unknown component and a place outside the box before Meep starts."""
    samples = {}
    for run in runs:
        name = Path(run).resolve().name
        if name in samples:
            raise ValueError(f"Two runs have the name {name}")
        with open(Path(run) / "snapshot.csv", newline="") as file:
            samples[name] = list(csv.DictReader(file))
        for row in samples[name]:
            if row["component"] not in SAMPLED_COMPONENTS:
                raise ValueError(f"{run}: unknown component {row['component']}")
            sample_place(row, mp.Vector3())
    return samples


def require_finite(values, what):
    """Refuse values that are not finite."""
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"Meep gives values that are not finite in {what}")


def write_samples(simulation, offset, rows, path):
    r"""meep_r<r>_<input>.csv: the rows of snapshot.csv of the run, with the value of Meep at the
    place of each sample (get_field_point, linear between the Yee points); \f$H_y\f$ in the rows
    of \f$B_y\f$. Every rank calls get_field_point in the same order."""
    values = [simulation.get_field_point(SAMPLED_COMPONENTS[row["component"]],
                                         sample_place(row, offset)).real for row in rows]
    require_finite(values, path.name)
    if mp.am_master():
        with open(path, "w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["component", "x_mm", "y_mm", "z_mm", "value"])
            for row, value in zip(rows, values):
                writer.writerow([row["component"], row["x_mm"], row["y_mm"], row["z_mm"],
                                 repr(value)])


def h5_file(path, attributes):
    """The h5 file with the attributes on rank zero and None on the other ranks, as a context
    manager."""
    if not mp.am_master():
        return contextlib.nullcontext()
    file = h5py.File(path, "w")
    file.attrs.update(attributes)
    return file


def create_group(file, name, places, offset):
    """A group of the file with the places of its values in mm (x_mm, y_mm, z_mm); None on the
    ranks without the file. places are the points of get_array_metadata."""
    if file is None:
        return None
    group = file.create_group(name)
    for axis, values, shift in zip(("x_mm", "y_mm", "z_mm"), places, offset):
        group.create_dataset(axis, data=np.asarray(values) + shift)
    return group


def write_plane(simulation, file, name, volume, offset):
    """The six components in a plane, with 32-bit values: get_array interpolates them linearly
    from the nearest Yee points to the points of get_array_metadata
    [meep2026PythonInterface, `get_array`]. Every rank calls get_array, which returns the whole
    array on every rank."""
    group = create_group(file, name, simulation.get_array_metadata(vol=volume)[:3], offset)
    for component_name, component in FIELD_COMPONENTS:
        values = simulation.get_array(component=component, vol=volume)
        require_finite(values, f"{component_name} of {name}")
        if group is not None:
            group.create_dataset(component_name, data=values.astype(np.float32))


def plane_volume(axis, face, offset):
    """The plane through the lower face of a layer of planes.bin, over the whole box."""
    across = "xyz".index(axis)
    center = [0.5 * (low + high) - shift for (low, high), shift in zip(BOX, offset)]
    size = [high - low for low, high in BOX]
    center[across], size[across] = face - offset[across], 0.0
    return mp.Volume(center=mp.Vector3(*center), size=mp.Vector3(*size))


def write_box(simulation, file, offset):
    """The six components in the whole box as in write_plane(), one plane of constant x at a
    time, so that no rank holds more than one plane of one component."""
    size = [high - low for low, high in BOX]
    places = simulation.get_array_metadata(vol=mp.Volume(center=mp.Vector3(),
                                                         size=mp.Vector3(*size)))[:3]
    group = create_group(file, "box", places, offset)
    for component_name, component in FIELD_COMPONENTS:
        dataset = (group.create_dataset(component_name, shape=tuple(map(len, places)),
                                        dtype=np.float32) if group is not None else None)
        for index, x in enumerate(places[0]):
            plane = mp.Volume(center=mp.Vector3(x, 0.0, 0.0),
                              size=mp.Vector3(0.0, size[1], size[2]))
            values = simulation.get_array(component=component, vol=plane)
            require_finite(values, f"{component_name} of the box")
            if dataset is not None:
                dataset[index] = values


def write_fields(simulation, offset, arguments, samples):
    r"""The files at the step N, with \f$\mathbf H\f$ synchronized to the time T of
    \f$\mathbf E\f$ [oskooi2010meep, Section 3]."""
    simulation.fields.synchronize_magnetic_fields()
    output, level = Path(arguments.output), arguments.level
    for name, rows in samples.items():
        write_samples(simulation, offset, rows, output / f"meep_r{level}_{name}.csv")
    attributes = {"time": simulation.meep_time(), "level": level, "courant": simulation.Courant,
                  "values": H5_VALUES}
    with h5_file(output / f"meep_r{level}_planes.h5", attributes) as file:
        for axis, face in PLANE_LAYERS:
            write_plane(simulation, file, f"{axis}={face:g}", plane_volume(axis, face, offset),
                        offset)
    if level in WHOLE_BOX_LEVELS:
        with h5_file(output / f"meep_r{level}_field.h5", attributes) as file:
            write_box(simulation, file, offset)


def advance(simulation, setup, steps):
    """Run N steps and refuse a run that does not end after the step N at the time T. Meep
    compares its time in single precision with the end of a run, so the run ends half a step
    before T."""
    time_step = setup.end_time / steps
    simulation.run(until=(steps - 0.5) * time_step)
    if (simulation.timestep() != steps
            or not math.isclose(simulation.meep_time(), setup.end_time, rel_tol=1e-12)):
        raise RuntimeError(f"Meep ended after {simulation.timestep()} steps at the time "
                           f"{simulation.meep_time()!r}, not after N = {steps} at T")
    log(f"step {steps}, time {simulation.meep_time():.12g} (T = {setup.end_time:.12g})")


def log(text):
    """Print on rank zero with the wall time since the start of the script."""
    if mp.am_master():
        print(f"[{time.perf_counter() - START:9.1f} s] {text}", flush=True)


def parse_arguments():
    """The level r, the output folder and the run folders from the command line."""
    parser = argparse.ArgumentParser(description="The Meep run of E28.typ.")
    parser.add_argument("--level", type=int, required=True,
                        help="r, the number of cubic cells per millimeter")
    parser.add_argument("--output", required=True, help="folder for the files of Meep")
    parser.add_argument("runs", nargs="+", help="output folders of chdr-experiment-e28")
    arguments = parser.parse_args()
    if arguments.level < 1:
        parser.error("--level must be positive")
    return arguments


def main():
    """Check the inputs and the start, run Meep to T and write the files."""
    arguments = parse_arguments()
    setup, samples = common_setup(arguments.runs), read_samples(arguments.runs)
    if mp.am_master():
        Path(arguments.output).mkdir(parents=True, exist_ok=True)
    radius = track_distance(setup)
    require_quadrature(setup, radius)
    require_field_laws(setup)
    table = FieldTable(setup, radius)
    require_table(table, setup, radius)
    simulation, offset, steps = make_simulation(setup, arguments.level)
    initialize_start(simulation, table, setup, offset)
    log(f"start written; level {arguments.level}, N = {steps}, S = {simulation.Courant:.6f}")
    advance(simulation, setup, steps)
    write_fields(simulation, offset, arguments, samples)
    log("files written")


def main_or_abort():
    """main() on every rank. An exception on one rank ends all ranks with MPI_Abort, so that no
    rank waits in a collective call of Meep for a rank that has failed."""
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        mp.abort("run_meep.py failed")


if __name__ == "__main__":
    main_or_abort()
