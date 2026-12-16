#!/usr/bin/env python3
r"""Write the reference of one E25 run into the folder `reference` of the run.

The files are those of E25.typ, section "reference files". The script calls `1d/chdr_1d.py`
with a `BeamCase` of the gap of the run, the kinetic energy, the duration
\f$\sigma_z/v\f$, the charge and \f$\varepsilon_r\f$ of the run. It reads every sample place
from the files of the run, so each reference value has the place of its sample. A field is that
of one electron times the bunch factor \f$b(f_m)\f$ of E25.typ (Eq. E25-bunch-factor), and an
energy of gap_scan.csv that of one electron times \f$b(f_m)^2\f$. The two spectrum files are
those of `chdr_1d.py`. The frequencies \f$f_m\f$ are those of energy.csv, so the run needs at
least one complete gate. A control run has no reference. `chdr_1d.py` describes electrons, so the
bunch charge must be negative.

Usage: python3 write_reference.py <run directory> [--jobs N] [--rtol R]
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHDR_1D = Path(__file__).resolve().parents[2] / "1d"
sys.path.insert(0, str(CHDR_1D))
import chdr_1d  # noqa: E402

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
CURVE_POINTS = 400  # values of x on the reference curve along x
CURVE_BAND = ("1", "40", "200")  # GHz from, GHz to, number of frequencies
GAPS_MM = np.arange(2.0, 8.0 + 0.125, 0.25)  # gaps of the reference curves of the gap
KY_COUNT, KY_DIVISOR = 31, 20  # k_y = n k_c / 20 for n = 0, ..., 30 (E25.meas06)
FIELD_COLUMNS = ("gap_mm", "m", "component", "x_mm", "y_mm", "z_mm", "re", "im")


@dataclass(frozen=True)
class Run:
    r"""The parameters of a main run, lengths in millimeters, and its frequencies \f$f_m\f$."""

    path: Path
    gapMm: float
    sigmaPerpMm: float
    sigmaZMm: float
    energyMeV: float
    chargeNc: float
    epsilonR: float
    frequencies: dict


def readFrequencies(path):
    r"""The frequencies \f$f_m\f$ in Hz from energy.csv, by the index m."""
    with (path / "energy.csv").open() as stream:
        frequencies = {int(row["m"]): float(row["f_Hz"]) for row in csv.DictReader(stream)}
    if not frequencies:
        raise SystemExit(f"{path}/energy.csv holds no complete gate")
    return dict(sorted(frequencies.items()))


def readRun(path):
    """The run of the folder `path`, from run.json and energy.csv."""
    record = json.loads((path / "run.json").read_text())
    effective = record["effective"]
    bunch, millimeters = effective["bunch"], effective["units"]["length_m"] * 1e3
    if "a" not in bunch:
        raise SystemExit("A control run has no gap and no reference")
    if bunch["charge_C"] >= 0:
        raise SystemExit("chdr_1d.py describes electrons; the bunch charge must be negative")
    return Run(path, bunch["a"] * millimeters, bunch["sigma_perp"] * millimeters,
               bunch["sigma_z"] * millimeters,
               record["input"]["parameters"]["kinetic_energy_eV"] / 1e6,
               abs(bunch["charge_C"]) * 1e9, effective["epsilon_r"], readFrequencies(path))


def beamCase(run, gapMm):
    r"""The `BeamCase` of E25.typ, section "reference", with the duration \f$\sigma_z/v\f$."""
    speed = chdr_1d.BeamCase(gapMm, run.energyMeV, 1.0, run.chargeNc, run.epsilonR).velocity
    pulsePs = run.sigmaZMm * 1e-3 / speed * 1e12
    return chdr_1d.BeamCase(gapMm, run.energyMeV, pulsePs, run.chargeNc, run.epsilonR)


def bunchFactor(case, run, frequency):
    r"""\f$b(f) = N_\mathrm e\, e^{-(2\pi f\sigma_z/v)^2/2}\,
    e^{(2\pi f\sigma_\perp/(\gamma v))^2/2}\f$ (E25.typ, Eq. E25-bunch-factor)."""
    along = 2 * math.pi * frequency * run.sigmaZMm * 1e-3 / case.velocity
    across = 2 * math.pi * frequency * run.sigmaPerpMm * 1e-3 / (case.gamma * case.velocity)
    return case.electronCount * math.exp(-0.5 * along**2) * math.exp(0.5 * across**2)


def fieldTask(case, frequency, factor, components, places, rtol):
    r"""`reconstructFields` times \f$b(f_m)\f$ at each place (mm), for the component of the
    sample there: E in V s/m, H in A s/m."""
    x, y, z = (np.asarray(places[k], float) * 1e-3 for k in range(3))
    electric, magnetic = chdr_1d.reconstructFields(case, frequency, x, y, z,
                                                   relativeTolerance=rtol)
    both = np.concatenate([electric, magnetic], axis=-1)
    index = np.array([COMPONENTS.index(name) for name in components])
    return factor * both[np.arange(index.size), index]


def runChdr1d(case, rtol, frequencyOptions, directory):
    """Run `chdr_1d.py` without fields and plots and return its folder of the case."""
    chdr_1d.main(["--gap-mm", repr(case.gapMm), "--energy-mev", repr(case.energyMeV),
                  "--pulse-ps", repr(case.pulsePs), "--charge-nc", repr(case.chargeNc),
                  "--epsilon-r", repr(case.epsilonR), "--rtol", repr(rtol), "--no-fields",
                  "--no-plots", "--output", str(directory), *frequencyOptions])
    return next(Path(directory).glob("case_*"))


def writeSpectra(run, case, rtol, target):
    r"""spectrum_fm.csv and parameters.json at the frequencies \f$f_m\f$, and spectrum_curve.csv
    at 200 frequencies from 1 to 40 GHz with equal ratios."""
    wavelengths = [repr(chdr_1d.LIGHT_SPEED / f * 1e6) for f in run.frequencies.values()]
    with tempfile.TemporaryDirectory() as directory:
        caseDir = runChdr1d(case, rtol, ["--wavelength-um", *wavelengths], directory)
        shutil.copy(caseDir / "spectrum.csv", target / "spectrum_fm.csv")
        shutil.copy(caseDir / "parameters.json", target / "parameters.json")
    band = ["--fmin-ghz", CURVE_BAND[0], "--fmax-ghz", CURVE_BAND[1], "--points", CURVE_BAND[2]]
    with tempfile.TemporaryDirectory() as directory:
        caseDir = runChdr1d(case, rtol, band, directory)
        shutil.copy(caseDir / "spectrum.csv", target / "spectrum_curve.csv")


def firstGateRows(path):
    """The rows of the first gate of probe.csv or profile_x.csv, without the column `gate`."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    first = min(int(row["gate"]) for row in rows)
    return [{k: v for k, v in row.items() if k != "gate"} for row in rows
            if int(row["gate"]) == first]


def rowPlaces(rows):
    """The components and the places (mm) of csv rows."""
    places = [[float(row[k]) for row in rows] for k in ("x_mm", "y_mm", "z_mm")]
    return [row["component"] for row in rows], places


def writeFieldCsv(run, case, rtol, name, target):
    """probe.csv or profile_x.csv of the reference, with the places of the run."""
    rows = firstGateRows(run.path / name)
    for m, frequency in run.frequencies.items():
        selected = [row for row in rows if int(row["m"]) == m]
        values = fieldTask(case, frequency, bunchFactor(case, run, frequency),
                           *rowPlaces(selected), rtol)
        for row, value in zip(selected, values):
            row["re"], row["im"] = repr(float(value.real)), repr(float(value.imag))
    with (target / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELD_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def profileSamples(path):
    """The samples of profiles_y_samples.csv, grouped by the profile q, in the file order."""
    profiles = {}
    with (path / "profiles_y_samples.csv").open() as stream:
        for row in csv.DictReader(stream):
            profiles.setdefault(int(row["q"]), []).append(row)
    return dict(sorted(profiles.items()))


def writeProfilesY(run, case, rtol, jobs, target):
    """profiles_y.bin of the reference, as the array [q][m][component][j][re, im] of
    little-endian 64-bit floating-point numbers, in the sample order of the run."""
    profiles = profileSamples(run.path)
    tasks = [(case, f, bunchFactor(case, run, f), *rowPlaces(rows), rtol)
             for rows in profiles.values() for f in run.frequencies.values()]
    with ProcessPoolExecutor(jobs) as pool:
        values = list(pool.map(fieldTask, *zip(*tasks)))
    array = np.stack([np.stack([v.real, v.imag], axis=-1) for v in values])
    array.astype("<f8").tofile(target / "profiles_y.bin")


def curveRows(run, case, rtol, frequency, m, rows):
    """The rows of the curve along x of one frequency: for each component 400 values of x
    between the two ends of the profile along x, at the y and z of its samples."""
    components, (x, y, z) = rowPlaces(rows)
    curve = np.linspace(min(x), max(x), CURVE_POINTS)
    result = []
    for name in COMPONENTS:
        if name not in components:
            continue
        at = components.index(name)
        places = (curve, np.full_like(curve, y[at]), np.full_like(curve, z[at]))
        values = fieldTask(case, frequency, bunchFactor(case, run, frequency),
                           [name] * CURVE_POINTS, places, rtol)
        result += [[m, name, *p, v.real, v.imag] for *p, v in zip(*places, values)]
    return result


def writeCurve(run, case, rtol, target):
    """profile_x_curve.csv: the reference curve of the field along x."""
    rows = firstGateRows(run.path / "profile_x.csv")
    with (target / "profile_x_curve.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["m", "component", "x_mm", "y_mm", "z_mm", "re", "im"])
        for m, frequency in run.frequencies.items():
            selected = [row for row in rows if int(row["m"]) == m]
            writer.writerows(curveRows(run, case, rtol, frequency, m, selected))


def modeRow(case, factor, m, frequency, n):
    r"""One row of modes.csv: `solveMode` at \f$k_y = n k_\mathrm c/20\f$, with the TE and TM
    amplitudes of the transmitted field at \f$x = 0\f$ along \f$\mathbf e_\mathrm{tr}\f$
    (E25.typ, Eq. E25-te-tm), times \f$b(f_m)\f$."""
    kz = 2 * math.pi * frequency / case.velocity
    ky = n * kz * math.sqrt(case.epsilonR * case.beta**2 - 1.0) / KY_DIVISOR
    mode = chdr_1d.solveMode(case, frequency, ky)
    transverse = np.array([0.0, -kz, ky]) / math.hypot(ky, kz)
    te = factor * np.dot(mode.transmittedE, transverse)
    tm = factor * np.dot(mode.transmittedH, transverse)
    return [m, frequency, n, ky, kz, mode.normalWave.real, mode.normalWave.imag,
            te.real, te.imag, tm.real, tm.imag]


def writeModes(run, case, target):
    r"""modes.csv: `solveMode` at the 31 wavenumbers \f$k_y\f$ of E25.meas06."""
    with (target / "modes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["m", "f_Hz", "n", "ky_per_m", "kz_per_m", "normal_wave_re_per_m",
                         "normal_wave_im_per_m", "te_re_V_s", "te_im_V_s", "tm_re_A_s",
                         "tm_im_A_s"])
        for m, frequency in run.frequencies.items():
            factor = bunchFactor(case, run, frequency)
            writer.writerows(modeRow(case, factor, m, frequency, n) for n in range(KY_COUNT))


def writeGapScan(run, rtol, target):
    r"""gap_scan.csv: `spectralRadiation` times \f$b(f_m)^2\f$ for the gaps 2 to 8 mm."""
    with (target / "gap_scan.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gap_mm", "m", "f_Hz", "dielectric_J_per_m_per_Hz",
                         "work_J_per_m_per_Hz"])
        for gap in GAPS_MM:
            case = beamCase(run, float(gap))
            for m, frequency in run.frequencies.items():
                flux, work, _ = chdr_1d.spectralRadiation(case, frequency, rtol)
                square = bunchFactor(case, run, frequency) ** 2
                writer.writerow([float(gap), m, frequency, flux * square, work * square])


def sha256(path):
    """The SHA-256 of a file, to record which code wrote the reference."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def writeRecord(run, case, rtol, target):
    """reference.json: the parameters of the reference and the code that wrote it."""
    record = {"run": str(run.path), "gap_mm": run.gapMm, "sigma_perp_mm": run.sigmaPerpMm,
              "sigma_z_mm": run.sigmaZMm, "pulse_ps": case.pulsePs,
              "kinetic_energy_MeV": run.energyMeV, "charge_nC": run.chargeNc,
              "epsilon_r": run.epsilonR, "relative_tolerance": rtol,
              "frequencies_Hz": run.frequencies,
              "bunch_factor": {m: bunchFactor(case, run, f) for m, f in run.frequencies.items()},
              "chdr_1d_sha256": sha256(CHDR_1D / "chdr_1d.py"),
              "write_reference_sha256": sha256(__file__)}
    (target / "reference.json").write_text(json.dumps(record, indent=2) + "\n")


def parseArguments(argv):
    """The folder of the run, the number of processes and the quadrature tolerance."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="folder of a main run of E25")
    parser.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--rtol", type=float, default=1e-8, help="as --rtol of chdr_1d.py")
    args = parser.parse_args(argv)
    if args.jobs < 1 or not 0 < args.rtol < 1:
        parser.error("Require --jobs >= 1 and 0 < --rtol < 1")
    return args


def main(argv=None):
    args = parseArguments(argv)
    run = readRun(args.run.resolve())
    case, target = beamCase(run, run.gapMm), run.path / "reference"
    target.mkdir(exist_ok=True)
    writeSpectra(run, case, args.rtol, target)
    for name in ("probe.csv", "profile_x.csv"):
        writeFieldCsv(run, case, args.rtol, name, target)
    writeCurve(run, case, args.rtol, target)
    writeProfilesY(run, case, args.rtol, args.jobs, target)
    writeModes(run, case, target)
    writeGapScan(run, args.rtol, target)
    writeRecord(run, case, args.rtol, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
