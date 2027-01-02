# Tests of the ChDR code

This directory holds the tests of the ChDR code, one directory per unit of the
code they test: `core/<unit>`, `opt-in/diagnostics`, `apps/<program>`, `1d`,
and `src/<component>` for the IPPL library changes made for ChDR. The tests of
the mesh example live in `../mesh/`. Shared test support is in `../testing/`.

This file lists every CTest entry: what it checks, against which reference,
from which source file, and how long it ran. The tables describe the code at
the time of writing; when a test changes, its row changes with it.

## Running the tests

Configure IPPL with `-DIPPL_ENABLE_CHDR=ON -DIPPL_ENABLE_FEL=ON
-DIPPL_ENABLE_FFT=ON -DIPPL_ENABLE_SOLVERS=ON -DBUILD_TESTING=ON
-DIPPL_ENABLE_UNIT_TESTS=ON` (see [`../README.md`](../README.md)). Then:

```sh
ctest --test-dir build -R '^chdr\.' -LE 'long|record' --output-on-failure   # fast set
ctest --test-dir build -R '^chdr\.' -L long --output-on-failure             # ladders and long runs
ctest --test-dir build -R '^chdr\.' -L record -V                            # reference functions and records
```

The entries are named `chdr.<unit>.<suite>[.<variant>]`. The variant `serial`
runs one process; `mpi2` runs two MPI ranks with one OpenMP thread each (the
mesh entries `chdr.mesh.mpi2` and `chdr.mesh.brick.mpi2` use two threads per
rank and declare four processors).
CTest counts the declared processors of each entry against `--parallel`.

The full configuration with MPI registers 229 enabled entries outside `experiments/`.
The fast selection includes 180 of them.
All 215 entries registered on 2026-11-03 passed in that day's full run, with
`--parallel 16`, in 703.94 s of wall time on a 16-core AMD Ryzen 9 9950X3D
(RelWithDebInfo, GCC 15.3, Open MPI 5.0.10, Kokkos 5.2.2). The timing columns
give individual entry times from that run. A pair `a / b` gives serial and
`mpi2`; commas separate cases in entry-pattern order. Entry times include
contention from other tests and will differ on other machines.

The `long` label describes work: roughly \f$10^8\f$ cell-steps (cells times
solves, summed over all runs of an entry), or long trajectories of 10000 steps
or ten wave periods. These thresholds are approximate: `medium.Convergence.*`,
`mur.reflection.*` and `medium.anisotropic.Phase.mpi2` remain in the fast
selection despite exceeding \f$10^8\f$ cell-steps; existing classifications of
ten-period runs are also retained. The `record` label selects record generation
and checks of reference functions that do not evolve the solver; these entries
can still check finiteness or the reference functions.
`unavailable` identifies skipped placeholders when a required interpreter,
MPI launcher or reader is absent. The `mpi` label identifies entries that
launch multiple MPI ranks, including launches inside Python scripts; a
one-process comparator does not carry it. A grouped row lists the union of
its variants' labels. The timeout is 180 s for `medium.Convergence.*`,
`medium.anisotropic.Phase.mpi2` and `mur.reflection.*`.

## How to read the tables

The experiment-owned CTest entry
[`chdr.experiments.e16-e17.reference`](../experiments/E16E17_normal_incidence_on_planar_dielectric_interface/test_analytic_reference.cpp)
uses the `record` label. It checks the continuum sampler in both incident media
by differentiating the potential, checking the tangential fields at the interface
and integrating the two energy fractions.

The E18/E19 reference check differentiates the TE and TM potentials,
checks the interface conditions and Brewster zero, and samples both initial histories.
It uses the `record` label. [Continuum reference check](../experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/test_analytic_reference.cpp)
The E18/E19 measurement checks use prescribed fields to verify the Fourier phases,
side energies and extrema in serial and on two MPI ranks.
They use the `unit` label. [Measurement checks](../experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/test_measurements.cpp)

The E20 reference check verifies the potential reflection and transmission coefficients
and the two continuity conditions at the dielectric interface.
It uses the `record` label. [Continuum reference check](../experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/test_analytic_reference.cpp)

`chdr.experiments.e21.comparison` checks that the two boxes use the same physical cells
and that the difference energy is assigned to the correct side of the interface.
[E21 comparison check](../experiments/E21_planar_dielectric_interface_through_open_faces/test_comparison.cpp)

The E22 reference check covers all six guided-mode frequencies,
the matching conditions at both dielectric interfaces and the periodic seam.
It uses the `record` label. [Guided-mode reference check](../experiments/E22_guided_modes_of_dielectric_slab/test_analytic_reference.cpp)

`chdr.experiments.e24.reference` and its `mpi2` variant check, on 2 cells per millimeter,
that the box holds no net charge and no net current for both sources,
that the folded sums of plane waves equal a direct sum over all signed terms,
that the solver reconstructs the field sums of the steady state of the mesh from its potentials,
that one solve with either source keeps that state to \f$3\cdot10^{-15}\f$,
and that the plane coefficients and \f$r_C\f$ of the continuum field are one and zero.
It uses the `unit` label. [E24 reference check](../experiments/E24_rigid_bunch_in_vacuum/test_reference.cpp)

`chdr.experiments.e25.checks` and its `mpi2` variant check that every E25 input is valid,
has the normalized charge \f$-1\f$ and has the energy surfaces of each measured gap inside its box,
that 10 inputs which each break one rule and side surfaces next to the Mur faces are refused,
that the passes of the four levels have 186, 372, 557 and 743 steps, and,
in a box smaller than those of E25 on 2 cells per millimeter,
that exactly the cells below the dielectric interface have \f$\varepsilon_r = 2.13\f$
(and none in the control), that the source has no mean along z in any column and no
\f$J_x\f$ or \f$J_y\f$, and that \f$\rho\f$ and \f$J_z\f$ of three cells equal E25.typ,
Eq. (E25-amounts), to \f$10^{-12}\f$.
It also checks the start of E25.typ: the 16-point Gauss-Legendre rule,
that \f$\lambda\f$ is the limit of the decaying branch for \f$\xi^2 - i\epsilon\f$,
that the 10-point and the 16-point rule give the same integral over \f$k_y\f$ to \f$10^{-11}\f$
on the standard box, and that one solve of the vacuum update keeps the start to \f$10^{-12}\f$
in every cell outside the outermost layers along x and y.
For E25.meas08 it checks that the gauge residual and the residual of Gauss's law satisfy
\f$\Gamma^{1/2} = -(G^1 - G^0)/h_t\f$ to \f$10^{-10}\f$ of the scale of \f$\Gamma^{1/2}\f$
in the cells of E25.meas08, with the dielectric.
For a current impulse at a dielectric sphere it checks the same residuals and continuity
after 1 and 32 solves with `TwoColor` and each gauge policy.
After one solve it compares the two potential energies with the work of the source
and checks the aligned field energy. The vector potential energy must stay constant.
It uses the `unit` label. [E25 checks](../experiments/E25_rigid_bunch_beside_planar_dielectric/test_checks.cpp)

`chdr.experiments.e28.checks` and its `mpi2` variant check that the four E28 inputs are valid,
have the normalized charge \f$-1\f$ and give the cell counts and the last solve \f$M\f$
of the table of the runs in E28.typ,
that 12 inputs which each break one rule are refused, and,
in a box smaller than that of E28 on 2 cells per millimeter,
that exactly the cells with \f$x < 0\f$ and \f$z > z_\mathrm M\f$ have \f$\varepsilon_r = 2.13\f$,
that the source has no \f$J_x\f$ or \f$J_y\f$,
that \f$\rho\f$ and \f$J_z\f$ of three cells at the bunch equal E25.typ,
Eq. (E25-amounts), for one bunch to \f$10^{-12}\f$,
and that a time step other than \f$T/(M - 1/2)\f$ and a box that is periodic along z are refused.
It also checks the start of E28.typ:
the window at seven distances on both sides of the bunch,
that the 10-point and the 16-point rule give the same integral over \f$k_y\f$ of the line
\f$m = 0\f$ to \f$10^{-11}\f$ on the box of E28 at \f$p = 2\f$,
that one solve keeps the start to \f$10^{-12}\f$ in the vacuum cells with \f$z \le 16\f$ mm
of a small box,
and that the start leaves every cell of the dielectric at exactly zero.
For the compared window of E28.meas01 it checks on every level the number of samples of
\f$E_x\f$, \f$E_z\f$ and \f$B_y\f$ along x and z against the bounds of E28.typ written out by
hand, with the first and the last sample inside and their neighbors outside.
It checks that a window beyond the box is refused,
and that the gathered samples of each of the six components come from its own field and cells,
for parts of a y-layer, for a whole x-layer and for a whole z-layer,
also when the samples extend over two ranks and when the lower or the upper rank owns none of them.
For `planes.bin` it checks on every level, in the boxes of E28 and E28-L,
that there are 66 arrays, each one whole cell layer of the box
along the axis and at the lower face of E28.typ written out by hand,
and that a layer between cell faces is refused.
For E28.meas03 it checks cell by cell that the residuals use exactly the cells
at least two cells from every Mur face,
and all cells along z when z is periodic, as in E25.meas08.
It uses the `unit` label. [E28 checks](../experiments/E28_rigid_bunch_past_dielectric_edge/test_checks.cpp)

"Reference" names what the test compares the code with:

| Reference | Meaning |
|---|---|
| exact lattice value | the exact solution of the discrete equations, computed independently of the solver; a correct code meets it to round-off (typically `1e-12` or `1e-13`) |
| continuum analytic | a closed-form solution of the continuous equations; the tolerance is a discretization error or an observed order of convergence |
| self-consistency | an identity, an invariant, a contract, or the equality of two code paths; "refusal" marks checks that a wrong input throws |
| one against two ranks | the same run on one rank and on two ranks |
| regression record | exact numerical or bitwise equality with values saved from an earlier run, or a record that the test only prints. |
| smoke | the program runs to the end and writes the expected files |

Most evolving solver tests also require, after their last solve, that the
normalized residuals of the divergence of the output B, the divergence of the
raw B, the three Faraday components and the Gauss formula are each at most
`1e-12` (`requireFinalIdentities` in `core/solver/support/MonitorTestSupport.h`). A
normalized residual is the residual of a cell divided by its uncancelled
absolute scale, maximized over the cells. The tables call these checks the final
identities. "Default step" means the inherited
step: \f$\Delta t=h/2\f$ on cubic Standard cells and \f$\Delta t=h_z\f$ for
NonStandard. R1, R2 and R2Prime are the E and B reconstruction conventions of
`ChdrSolver`; "collocated" and "staggered" are its two spatial readings.

The six former acceptance cases now have ordinary CTest entries: anisotropic
vacuum refinement in both readings, anisotropic medium fields and phase, Mur
reflection in an anisotropic medium, and oblique incidence from a dielectric
with a rank seam at the interface. Their rows give the individual checks.

## Overview

| Directory | Entries | Test code (files, lines) | Time sum (s), all / fast set |
|---|---|---|---|
| `src/FieldLayout` | 2 | 1, 215 | 3 / 3 |
| `src/MaxwellSolvers` | 12 | 14, 1934 | 33 / 33 |
| `core/material` | 12 | 11, 1726 | 10 / 10 |
| `core/simulation` | 2 | 1, 218 | 3 / 3 |
| `core/source` | 2 | 1, 151 | 3 / 3 |
| `core/input` | 2 | 3, 627 | 14 / 14 |
| `core/solver/support` | 10 | 14, 1489 | 23 / 23 |
| `core/solver/operators` | 23 | 7, 1484 | 104 / 27 |
| `core/solver/accuracy` | 94 | 19, 4013 | 5914 / 411 |
| `core/solver/mur` | 23 | 15, 2250 | 652 / 67 |
| `core/solver/formulation` | 2 | 7, 2497 | 4 / 4 |
| `opt-in/diagnostics` | 16 | 10, 3002 | 27 / 27 |
| `apps/vacuum-wave` | 13 | 13, 2096 | 71 / 71 |
| `apps/planar-interface` | 5 | 2, 405 | 705 / 8 |
| `apps/interface-movies` | 3 | 1, 144 | 17 / 17 |
| `../mesh` | 7 | 2, 714 | 7 / 7 |
| `1d` | 1 | 1 (in `../1d/`), 199 | 1 / 1 |

"Test code" counts the current C++ sources, headers and Python files in each
test directory (CMake files excluded). The mesh row counts only
`test_geometry.cpp` and `verify_mesh_output.py`; the `1d` row counts
`../1d/test_chdr_1d.py`. The "Source (lines)" columns give current file lengths
after the directory split. The time sums add the individual entry times from
the full run. The fast-column entries were measured while long and record
entries also ran; their sum is not the elapsed time of a separate fast run.

## `src/FieldLayout`: per-axis periodic layouts

`PeriodicAxes.cpp` tests IPPL field layouts that carry one periodicity flag per
axis. CMake enters `tests/src` only when IPPL is the top-level project. Run it
with `ctest --test-dir build -R '^chdr\.src\.PeriodicAxes\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.src.PeriodicAxes.{serial,mpi2}` | `PeriodicAxes.cpp` (215) · `PeriodicAxes` (5 tests) | On a 6 by 5 by 4 box, for all 8 periodicity masks and 3 split axes, `fillHalo()` gives every allocated cell the label that the oracle `haloSourceIndex` predicts (ghosts beyond an open face keep the sentinel −1), and `accumulateHalo()` gives every owned cell the predicted deposit sum; the multigrid preconditioner refuses a mixed layout and accepts uniform ones. | exact lattice value; refusal | `unit`, `mpi` | 1.6 / 1.6 |

## `src/MaxwellSolvers`: Mur faces of the FDTD potential solvers

These tests check the IPPL changes to `StandardFDTDSolver` and
`NonStandardFDTDSolver` for open faces: the face description `FDTDBoundary`
and its validation, the cells that the interior stencil writes, the Mur
weights at a general speed and their dispatch to faces, edges and corners, the
halo exchange after the Mur update, and the potential ghosts beyond absorbing
faces. `BoundaryOracles.h` and `OuterLayerOracles.h` hold expected values
written independently of the solvers; `ShippedOrderSolver.h` restores the
original finishing order (halo exchange, then Mur) as a negative control.
[`HaloOrder.md`](src/MaxwellSolvers/HaloOrder.md) and
[`OpenFaceClosure.md`](src/MaxwellSolvers/OpenFaceClosure.md) describe two
suites in more detail. Run the tests with
`ctest --test-dir build -R '^chdr\.src\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.src.HaloOrder.mpi2` | `HaloOrder.cpp` (92), `HaloOrderMixed.cpp` (111), `HaloOrderPulse.cpp` (113) · `HaloOrder.*` (6 tests) | The affine drift checks on one and two ranks: the scaled error is at most `1e-12` over 64 steps, and the old-order control misses in the mixed box. A Gaussian pulse over 256 steps crosses the rank seam and matches a one-rank solver to `1e-13` of its maximum; the old-order control differs by at least `1e-3`. | exact lattice value; one against two ranks | `unit`, `mpi` | 5.2 |
| `chdr.src.OpenBoundaryRegression.{serial,mpi2}` | `OpenBoundaryRegression.cpp` (161) · `OriginalOrder` | Over 256 steps from fixed pseudo-random histories, the potentials, E, raw B and averaged B are bitwise equal to those of the old finishing order with the same kernels, in periodic and all-absorbing Standard and NonStandard boxes; the absorbing boxes exclude the outermost owned E and B layer and run on `MPI_COMM_SELF` in both entries, so only the periodic cases use two ranks. | regression record (bitwise) | `unit`, `mpi` | 6.3 / 6.6 |
| `chdr.src.OpenFaceClosure.{serial,mpi2}` | `OpenFaceClosure.cpp` (158) · `OpenFaceClosure` (4 tests) | After `prepareHistories()`, E and raw B on the outermost layer match a 40-coefficient polynomial oracle to `1e-13` of the analytic maximum, zero ghosts miss by at least 0.1, and one step of either stencil closes the ghosts of the new level; `mpi2` also compares two ranks with a one-rank replay. | exact lattice value; one against two ranks | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.src.FDTDBoundary.{serial,mpi2}` | `FDTDBoundary.cpp` (140) · `FDTDBoundary` (4 tests) | `fromLayout` marks exactly the faces of open axes as Mur faces of speed 1 for all 8 axis patterns, and `validateBoundary` refuses invalid speeds, mismatched face kinds, wrong ghost widths, too few cells and (two ranks) a rank with one cell. | refusal; exact lattice value (cell sets) | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.src.MurSpeed.serial` | `MurSpeed.cpp` (211) · `MurSpeed` (2 tests) | The face, edge and corner Mur weights at speeds 0.6, 1 and 1.2 match the closed forms to \f$4\epsilon\f$ times the largest weight, and at speed 1 their bits equal the original unit-speed arithmetic. | exact lattice value; regression record (bitwise) | `unit` | 1.6 |
| `chdr.src.InteriorBounds.{serial,mpi2}` | `InteriorBounds.cpp` (186) · `InteriorBounds` (5 tests, 2 compile-time checks) | One step of either stencil without the boundary update writes \f$\Delta t^2\f$ into exactly the interior cells of the oracle mask for all 8 axis patterns; the solver constructors refuse invalid descriptions before any communication. | exact lattice value; refusal | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.src.MurDispatch.{serial,mpi2}` | `MurDispatch.cpp` (252) · `MurDispatch` (3 tests) | Checks each owned component against the selected Mur primitive with distinct histories, including unequal speeds on opposite faces. With a different speed in each cell from `setMurCellSpeeds()`, each face, edge and corner row must use the speed of the cell that it writes. Direct calls also check paired, one-sided, upper-only and empty face selections. `setMurCellSpeeds()` refuses a view with other extents and a zero speed in one boundary cell, and accepts a zero speed in an interior cell, which Mur does not read. | independent incident-face mask and primitive outputs; refusal | `unit`, `mpi` | 1.6 / 1.6 |

## `core/material`: material owner and dielectric interfaces

`test-chdr-material` tests `MaterialOwner`: the rasterization of a permittivity
map onto cells, the exact global statistics, the ghost cells at rank seams and
at periodic or open faces, and the cached coefficient fields of the O1-VS
formulation. `OwnerOracles.h` gives the expected value of every allocated cell
independently of the owner. The rasterization, halo and complete-map cases
repeat with each axis as the split axis; the two tests of homogeneous values
use the split along x only. Run the tests with
`ctest --test-dir build -R '^chdr\.material\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.material.Owner.{serial,mpi2}` | `test_owner.cpp` (119) · `MaterialOwner` (2 tests) | On a 12 by 14 by 16 grid, every allocated permittivity cell is bitwise equal to the map at its clamped source cell, and count, checksums, minimum and maximum equal a serial host scan; a NaN map makes `homogeneousValue()` throw. | exact lattice value; one against two ranks | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.material.Halo.{serial,mpi2}` | `test_halo.cpp` (78) · `MaterialHalo` (3 tests) | With a distinct integer per cell, no allocated cell (faces, edges, corners, rank seams) differs from its source cell, for periodic, open and the 6 mixed axis patterns. | exact lattice value | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.material.Derived.{serial,mpi2}` | `test_derived.cpp` (103) · `MaterialDerived` (2 tests) | Every allocated cell of \f$Q=\varepsilon^{-2}\f$ and of the three harmonic face fields is bitwise equal to its closed form; the cache returns the same storage and refuses use before `derive`. | exact lattice value; self-consistency (cache, refusal) | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.material.Reconstruction.{serial,mpi2}` | `test_reconstruction.cpp` (291) · `MaterialReconstruction` (8 tests) | In a rectangular cell, a shifted plane cuts a slab and an oblique plane cuts off a tetrahedron. Check their fractions, normals and offsets. An aligned plane and a graded profile need no plane fit. A sheet with opposite interfaces and a junction of three media are flagged. Check the plane fractions also for vanishing projected widths. On each split axis check all slab indices at rank seams, including intersections of open and periodic boundaries. Check the counts, occupancy, extrema and flags for a layer missed by every center, a smooth profile and a sheet with two cuts. A bad sample or a disagreement of the two samplers stops setup on every rank. | exact geometry, refusal | `unit`, `mpi` | — |
| `chdr.material.ProjectedFaces.{serial,mpi2}` | `test_projected_faces.cpp` (220), `InterfaceMaps.h` (110) · `MaterialProjectedFaces` (5 tests) | The projected face permittivity of cut cells on rectangular cells. Without a cut cell every allocated cell has the bits of the harmonic face permittivity. For a slab with both sides inside a cell, normal to each axis in turn, it equals the arithmetic mean over the cell face and the inverse mean over the link to `1e-10`. The formula for one cell face gives plain fractions to `1e-14`, for tilted and for opposite normals and with one or both cells cut. For a tilted slab and an ellipsoid every allocated cell equals an evaluation from the global index to `1e-10`, for periodic, open and mixed grids and each split axis, with the three outer layers of an open axis uncut. | closed form; evaluation without a field | `unit`, `mpi` | — |
| `chdr.material.CoupledAction.{serial,mpi2}` | `test_coupled_action.cpp` (522), `CoupledProblem.h` (71) · `MaterialCoupledAction` (12 tests) | The products with the coupled permittivity matrix M of cut cells and with its inverse, on rectangular cells. The means of the permittivity over one cell and its cell faces, the ratios of its cell faces and the diagonal matrix B of M beside it equal plain fractions to `1e-14`. B stays finite for two permittivities near `1e154`. A slab on cell faces gives no coupling and the bits of the harmonic face permittivity, and every product is then the one with B alone. A plane through a cell center gives no coupling either, but another B. For a tilted plane M maps the exact tangential electric field to the exact flux and the exact electric field of a constant normal displacement to this displacement, and the inverse maps both back, to `2e-6` (the offset of the reconstructed plane). The inverse and the symmetry hold to `1e-12`, and the product with the magnitudes of the inverse factors is a majorant. The bits of all products with their ghosts do not depend on the split axis, for periodic, open and mixed grids. The list of the active cell faces has each cell face of a factor once, and the factors neither read nor change another one. An odd number of cells on a periodic axis and an invalid interface on one rank stop the setup on every rank. | exact fields of a plane; plain fractions; one split against another; refusal | `unit`, `mpi` | — |

## `core/simulation`: simulation manager

`test-chdr-simulation` tests `ChDRSimulationManager`, the class that builds and
advances every ChDR run. The expected call lists follow from the contract of
`ippl::BaseManager::run`. Only the source test compares field values. Run the tests with
`ctest --test-dir build -R '^chdr\.simulation\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.simulation.unit.{serial,mpi2}` | `test_simulation.cpp` (218) · `Simulation` (6 tests) | The manager records the expected observer states and solve counts for `advance` and `run`, keeps the open-periodic-open layout and the safety factor, selects the vacuum update without material, uses an explicit step, keeps independent observation schedules, and refuses invalid steps and (two ranks only) a rank with one cell. Three solves with a source from `setSourceSampler` give the same bits in both potential slots as three solves with `writeSource` called by hand before each solve. | self-consistency (call contract, refusal, bitwise equality) | `unit`, `mpi` | 1.6 / 1.6 |

## `core/source`: source of a rigid moving charge

`test-chdr-source` tests `source::RigidChargeAlongZ` on 4 by 4 by 16 periodic cells of the
width 0.5 with the vacuum solver in the staggered placement. Run the tests with
`ctest --test-dir build -R '^chdr\.source\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.source.unit.{serial,mpi2}` | `test_rigid_charge.cpp` (151) · `RigidChargeAlongZ` (3 tests) | For a charge that is neither Gaussian nor separable along z, moving with \f$\beta = 0.6\f$, the continuity ratio of `Monitors::continuity` stays below \f$10^{-14}\f$ at the source indices 1, 26, 27 (the reduction of \f$\beta t\f$ by whole periods changes there), 2000 and \f$10^6\f$. A uniform density 1.5 moving with \f$\beta = -0.4\f$ gives \f$\rho = 1.5\f$, \f$J_z = -0.6\f$ and \f$J_x = J_y = 0\f$ to \f$10^{-12}\f$. The collocated placement, a solver without loaded histories and \f$\beta = 1\f$ are refused. | integral form of the continuity equation; exact values; refusal | `unit`, `mpi` | 1.6 / 1.6 |

## `core/input`: common input and SI units

`test-chdr-input` tests the common YAML input of the three programs: strict
keys and types, partial overrides, the SI scale factors and the conversion of
an SI duration to steps. It also tests the entries of the run record that name
the material law of the solver. `check_runs.py` runs `chdr-vacuum-wave`,
`interface-movies` and `planar-interface` once in code units and once in SI
units and compares every published number; without Python 3, CMake keeps
the entry as an `unavailable` placeholder. Run both with
`ctest --test-dir build -R '^chdr\.input\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.input.unit.serial` | `test_input.cpp` · `RunInput` (2 tests) | The reader requires `--input FILE` and refuses unknown keys, malformed step counts and schedules, invalid units, mixed selectors and broken YAML; the SI factors for 1 mm equal fixed CODATA 2022 values, and an SI duration converts to an exact number of steps. | refusal; closed-form SI factors | `unit` | 1.6 |
| `chdr.input.unit.serial` | `test_run_record.cpp` (162) · `RunRecord` (6 tests) | `describeRun()` for a slab that cuts 64 cells. With the treatment `Diagonal` and O1-VS the solver section holds both names of the treatment, the three cell counts (64 cut, and 0 or 60 in the unsmoothed outer layers of a periodic or an open box), the scalar and the transverse bound of `ChdrSolver::materialLaw()`, their scope and the reduced time-step bound. It names the gauge coefficient `uniform` and a largest local gauge parameter of one. With `GaugeCoefficient::RaisedForStability` and \f$\alpha=5/4\f$ it names `raised_for_stability`, the parameter and the largest local gauge parameter of the solver, which is above the parameter while the scalar bound is one up to rounding. A `Homogeneous` solver records the treatment of its owner with its counts, the uniform gauge coefficient, no bound and no local gauge parameter. A sheet inside one cell layer gives 64 flagged cells and no cut cell, and the record names `diagonal` as requested and `disabled` as in effect. For a requested `TwoColor`, the record distinguishes the coupled and uncut maps and names both bounds for the actual update. Without a treatment the record has no cell count. | values of the solver | `unit` | — |
| `chdr.input.runs.si` | `check_runs.py` (275) | Each program runs one case in code units and again for the equal SI duration (`chdr-vacuum-wave` and `interface-movies` 4 steps; `planar-interface` its complete pulse of 1180 steps); every SI number (record factors, VTK origin, spacing, times, fields, CSV columns, spectra) equals the code-unit number times its factor to relative `2e-12`. The solver section of each record holds the Standard stability bound of its mesh to `2e-12` and names the way in which the program chose its time step. For the two programs with O1-VS it names the treatment `disabled` and the gauge coefficient `uniform`, holds no cell count, both bounds equal to one and a largest local gauge parameter equal to `formulation_alpha`; the record of `chdr-vacuum-wave` has none of these entries. | self-consistency (SI run against code-unit run); exact lattice value (bound) | `integration` | 11.9 |

## `core/solver`: the potential solver

The solver tests have four executables, one per directory below. Together they
register 150 entries; the O1-VS formulation has its own two entries in the next
section. Source filenames in these tables are relative to `tests/core/solver/`.
Shared headers keep their full paths when another directory uses them.
All fast solver entries run with
`ctest --test-dir build -R '^chdr\.solver\.' -LE 'long|record' --output-on-failure`.

### `support/`: rank utilities and comparisons

`test-chdr-solver-support` checks owned-cell gathering, stable statistics and
the one-rank replay. `support/SerialReference.h` repeats a distributed run on
`MPI_COMM_SELF` at rank 0; `support/OwnedStatistics.h` computes maxima and
pairwise sums over owned cells. The Python scripts prepare record directories
and compare the records produced by the accuracy tests. Selecting
`chdr.solver.ranks` runs its full 34-entry fixture chain; selecting
`chdr.solver.medium.ranks` runs preparation and its four producer entries.
Without Python 3 or an MPI launcher, the two scripts of each chain remain
registered as `unavailable` placeholders.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.gather.{serial,mpi2}` | `support/test_gather.cpp` (77) · `RankGather` (2 tests) | `gatherOwned` returns on rank 0 exactly the owned values in global order without halo cells, for each split axis; a repeated index throws. | exact lattice value; refusal | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.ranks.prepare` | `support/prepare_rank_records.py` (26) | Moves earlier records aside and creates empty record directories; it checks nothing. | smoke (fixture setup) | `unit`, `ranks` | 0.1 |
| `chdr.solver.ranks` | `support/compare_ranks.py` (163) | The one-rank and two-rank directories hold the same 193 records, and they agree per cell to `1e-13` of the field maximum and in maxima, sums, residuals and phases to `1e-12`. | one against two ranks | `unit`, `ranks` | 12.4 |
| `chdr.solver.serial_reference.{serial,mpi2}` | `support/test_serial_reference.cpp` (53), `support/SerialReference.h` (200) · `SerialReference` | Eight solves of the sourced wave agree with a one-rank replay per cell to `1e-13` of the field maximum and in maximum and sums to `1e-12`; only the `mpi2` entry compares two decompositions. | one against two ranks | `unit`, `mpi` | 1.7 / 1.6 |
| `chdr.solver.statistics.{serial,mpi2}` | `support/test_statistics.cpp` (116), `support/OwnedStatistics.h` (190) · `StableStatistics` (4 tests) | Pairwise sums are exact for leaves \f$2^{53},1,1,1,1\f$ and for integer fields with NaN ghosts; an owned NaN makes the maximum infinite and the sums non-finite. | exact lattice value; self-consistency (NaN guard) | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.medium.ranks.prepare` | `support/prepare_rank_records.py` (26) | Creates empty record directories under `runs/medium-ranks`; it checks nothing. | smoke (fixture setup) | `unit`, `ranks` | 0.0 |
| `chdr.solver.medium.ranks` | `support/compare_ranks.py` (163) | The 36 medium records of one and two ranks agree per cell to `1e-13` of the field maximum and in sums and phases to `1e-12`. | one against two ranks | `unit`, `ranks` | 0.3 |

### `operators/`: construction, differences and timestep

`test-chdr-solver-operators` checks the solver contract, the spatial operators,
periodic setup, and timestep bounds in vacuum and homogeneous media. It also
runs the bounded-history cases and the stability-endpoint records. The name
`compact` is the earlier name of the staggered difference.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.contract.{serial,mpi2}` | `operators/test_solver_contract.cpp` (222) · `ChdrSolverContract` (8 tests) | With R1, `ChdrSolver` gives E and B exactly equal to IPPL's Standard solver (maximum difference zero) after each of 128 steps of a vacuum plane wave; it declares the label times and the observation labels of charge and current from the time placement table, honours the selected reconstruction and refuses a halo width of 2, rebinding, distinct layout owners and (two ranks) a rank with one cell. | regression record (exact numerical equality); refusal | `unit`, `mpi` | 1.7 / 1.6 |
| `chdr.solver.compact.serial` | `operators/test_compact.cpp` (85) · `CompactOperators` | The forward and backward `staggeredDifference` of one sampled sine mode equal the signed half-cell symbol on each axis to `1e-12`. | exact lattice value | `unit` | 1.6 |
| `chdr.solver.staggered.{serial,mpi2}` | `operators/test_staggered.cpp` (378) · `ChdrStaggered` (7 tests) | In the staggered reading with R2, the two-pass Laplacian equals the 7-point Laplacian on rough data, the discrete identities and the continuity monitor hold to `1e-12`, discrete gauge waves give E and B at most `1e-12` of the gradient scale, and R1, R2Prime and NonStandard are refused. | exact lattice value; self-consistency (identities, refusal) | `unit`, `mpi` | 2.4 / 2.1 |
| `chdr.solver.setup.{serial,mpi2}` | `operators/test_setup.cpp` (105) · `BoxSetup` (2 tests) | After `preparePotentialHalo`, every allocated cell of the four-potential (faces, edges, corners) equals the periodic copy of its integer identifier, for each split axis; invalid geometries throw. | exact lattice value; refusal | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.operators.{serial,mpi2}` | `operators/test_operators.cpp` (122) · `Operators` | The Standard and NonStandard `laplacian` and the `centeredDifference` of one mode on unequal spacings equal an independently coded Fourier symbol to `1e-12`. | exact lattice value | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.timestep.{serial,mpi2}` | `operators/test_timestep.cpp` (381) · `TimeStep` (3 tests) | Safety factors 0.2, 0.9 and 0.98 give \f$\Delta t=S\,\Delta t_{\max}\f$ to `1e-15`, invalid factors and step changes after a solve throw, `admitsTimeStep()` accepts the next double below the bound and the bound itself for NonStandard only, a new solver keeps the step of its base through `initialize()`, `timeStepSelection()` names the last setter, `initialize()` keeps a chosen step with its selection, and at \f$1.02\,\Delta t_{\max}\f$ random histories grow at least 1000-fold within 60 solves. | exact lattice value (bound); refusal | `unit`, `mpi` | 1.8 / 1.7 |
| `chdr.solver.long.timestep.{StandardBounded,AnisotropicBounded,NonStandardBounded}.{serial,mpi2}` | `operators/test_timestep.cpp` (381) · `TimeStepLong` (one test each) | At \f$0.98\,\Delta t_{\max}\f$, over 10000 solves, the maximum of random histories in the last 1000 post-solve samples is at most twice the maximum in the first 1000. | self-consistency (envelope bound) | `long`, `mpi` | 4.2 / 3.8, 6.6 / 5.1, 15.0 / 9.9 |
| `chdr.solver.record.endpoint.{serial,mpi2}` | `operators/test_endpoint_records.cpp` (191) · `TimeStepRecords` (4 tests) | At the stability bound \f$S=1\f$, prints the amplitude of the highest periodic scalar mode for 256 steps beside the host recurrence; it asserts only finite values and the final identities. | regression record (prints only) | `unit`, `mpi` | 2.4 / 2.1 |
| `chdr.solver.medium.TimeStep.{serial,mpi2}` | `operators/test_timestep.cpp` (381) · `MediumTimeStep` | The step setter gives \f$S\sqrt{\varepsilon/\sum_d h_d^{-2}}\f$ to `1e-15` and refuses invalid factors; `admitsTimeStep()` applies its endpoint rule at the bound of the Homogeneous update; above the bound random histories grow at least 1000-fold. | exact lattice value (bound); refusal | `unit`, `mpi` | 1.7 / 1.7 |
| `chdr.solver.medium.long.TimeStep.{serial,mpi2}` | `operators/test_timestep.cpp` (381) · `MediumTimeStepLong` | At safety 0.98 over 10000 steps, the late maximum of random histories is at most twice the early maximum. | self-consistency (envelope bound) | `long`, `mpi` | 18.0 / 14.2 |

### `accuracy/`: waves, refinement and reconstruction

`test-chdr-solver-accuracy` contains the manufactured solutions, wave and
refinement cases, reconstruction checks and the homogeneous-medium cases
other than timestep. The following subsections group these entries by subject.

#### Manufactured solution and rank comparison

These entries test the evolution under a manufactured discrete source and the
agreement of one-rank and two-rank runs. The producers (`manufactured`,
`rank_cases`, the 12 ladders below, `dispersion` and `convergence.staggered`)
write owned fields below `CHDR_SOLVER_RECORD_ROOT`; the CTest fixtures run
`chdr.solver.ranks.prepare` first and `chdr.solver.ranks` last. Selecting
`chdr.solver.ranks` alone therefore runs 34 entries. Without Python 3 or an MPI
launcher, CMake registers the two script entries with the label `unavailable`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.manufactured.{serial,mpi2}` | `accuracy/test_manufactured.cpp` (329) · `Manufactured` (2 tests) | For R1, R2 and R2Prime, 256 solves driven by a sampled discrete manufactured source keep all four potentials within `1e-12` of the exact samples; a charge sampled half a step late misses by at least `1e-3`. | exact lattice value | `unit`, `mpi` | 12.1 / 7.5 |
| `chdr.solver.rank_cases.{serial,mpi2}` | `accuracy/test_ranks.cpp` (169) · `RankCases` (3 tests) | Writes the fields of two ten-period gauge-wave runs (Standard, NonStandard) and of six monitor runs on rough data (three configurations, with and without Nyquist content) for the rank comparison; in process it asserts only the final identities. | one against two ranks (producer) | `unit`, `mpi` | 4.1 / 3.2 |

#### Refinement ladders and wave norms

Each of the 12 `convergence` entries runs one refinement ladder (\f$N=16,32,64\f$,
one period, split x) for one stencil, one wave family and one reconstruction,
and asserts the observed orders \f$\log_2(e_{32}/e_{64})\f$ against the
continuum wave. The pair (64, 128) and the first-order R1 control run in the
`long.Convergence` entries. Run them with
`ctest --test-dir build -R '^chdr\.solver\.(convergence\.(Standard|NonStandard)|wave_norms)\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.convergence.{Standard,NonStandard}.Mixed.R1.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204), `accuracy/Convergence.h` (391) · `Convergence.*MixedR1` | For the source-free mixed wave with R1, the B order is at least 1.8 on (32, 64); final identities. | continuum analytic | `unit`, `mpi` | 3.5 / 2.8, 6.0 / 4.3 |
| `chdr.solver.convergence.{Standard,NonStandard}.Mixed.{R2,R2Prime}.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204), `accuracy/Convergence.h` (391) · `Convergence.*Mixed{R2,R2Prime}` | For the mixed wave, the E, B and Gauss-residual orders are at least 1.8 on (32, 64); final identities. | continuum analytic | `unit`, `mpi` | 3.6 / 3.1, 3.6 / 3.5, 6.1 / 4.3, 6.1 / 4.9 |
| `chdr.solver.convergence.{Standard,NonStandard}.Sourced.R1.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204), `accuracy/Convergence.h` (391) · `Convergence.*SourcedR1` | For the sourced Lorenz-gauge wave with R1, the B order is at least 1.8 on (32, 64), and the gauge-residual order is at least 1.8 when the fine gauge error exceeds `1e-12`; final identities. | continuum analytic | `unit`, `mpi` | 4.2 / 3.8, 7.8 / 4.9 |
| `chdr.solver.convergence.{Standard,NonStandard}.Sourced.{R2,R2Prime}.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204), `accuracy/Convergence.h` (391) · `Convergence.*Sourced{R2,R2Prime}` | For the sourced wave, the E, B and Gauss orders are at least 1.8 on (32, 64), and the gauge order is at least 1.8 when the fine gauge error exceeds `1e-12`; final identities. | continuum analytic | `unit`, `mpi` | 4.2 / 3.3, 4.3 / 3.8, 7.9 / 5.3, 8.0 / 5.0 |
| `chdr.solver.wave_norms.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204), `accuracy/WaveNorms.h` (220) · `WaveNorms` | The gauge ratio that `waveErrors` measures equals an independent complex-amplitude calculation to `1e-12` for R1, R2 and R2Prime. | exact lattice value | `unit`, `mpi` | 1.6 / 1.6 |

#### Long ladders and gauge-residual histories

`accuracy/test_convergence_long.cpp` and `accuracy/test_staggered_convergence.cpp` extend the
ladders to \f$N=128\f$. `accuracy/test_gauge_growth.cpp` evolves a wave for ten periods
and records the global \f$L^2\f$ norm of the discrete gauge residual after every
solve. Run them with
`ctest --test-dir build -R '^chdr\.solver\.(long\.(Convergence|staggered|GaugeGrowth|anisotropic)|convergence\.staggered)\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.long.Convergence.Standard.{serial,mpi2}` | `accuracy/test_convergence_long.cpp` (46) · `LongConvergence.Standard` | The six collocated ladders (mixed and sourced wave, R1, R2, R2Prime) on \f$N=16\f$ to 128: B order, and for R2 and R2Prime the E and Gauss orders, at least 1.8 on (32, 64) and (64, 128); R1 E and Gauss order between 0.8 and 1.2 on (64, 128); for the sourced wave the gauge order at least 1.8 when the fine gauge error exceeds `1e-12`; final identities at every level. | continuum analytic | `long`, `mpi` | 333.1 / 188.8 |
| `chdr.solver.long.Convergence.NonStandard.{serial,mpi2}` | `accuracy/test_convergence_long.cpp` (46) · `LongConvergence.NonStandard` | The same six ladders and rules on NonStandard meshes \f$N\times N\times 3N/2\f$. | continuum analytic | `long`, `mpi` | 633.0 / 340.1 |
| `chdr.solver.convergence.staggered.{serial,mpi2}` | `accuracy/test_staggered_convergence.cpp` (42) · `StaggeredConvergence.Quick` | The mixed and the sourced wave with R2 in the staggered reading on \f$N=16,32,64\f$: E, B and Gauss orders at least 1.8 on (32, 64), and for the sourced wave the gauge order at least 1.8 when the fine gauge error exceeds `1e-12`; it also writes rank records. | continuum analytic | `unit`, `mpi` | 6.4 / 5.2 |
| `chdr.solver.long.staggered.{serial,mpi2}` | `accuracy/test_staggered_convergence.cpp` (42) · `LongStaggeredConvergence.Standard` | The staggered ladders on \f$N=16\f$ to 128 with the same rules on both pairs. | continuum analytic | `long`, `mpi` | 109.6 / 54.0 |
| `chdr.solver.long.anisotropic.Collocated.mpi2` | `accuracy/test_convergence_long.cpp` (46) · `AnisotropicConvergence.Collocated` | A sourced R2 wave on the anisotropic mesh \f$(5N/4,25N/16,N)\f$, \f$N=16,32,64,128\f$, at safety 0.9: finite errors at every level, E, B and Gauss orders at least 1.8 on the two finest pairs, final identities, and a one-rank replay at every level (`1e-13` per cell, `1e-12` in reductions). | continuum analytic; one against two ranks | `long`, `mpi` | 203.7 |
| `chdr.solver.long.anisotropic.StaggeredRecord.mpi2` | `accuracy/test_staggered_convergence.cpp` (42) · `AnisotropicConvergence.StaggeredRecord` | The same anisotropic sourced ladder in the staggered reading. It requires finite error norms at every level and records the orders, identities and one-rank replay differences; it applies no order, identity or replay-error bounds. | regression record; finiteness | `long`, `mpi` | 217.2 |
| `chdr.solver.long.GaugeGrowth.{Standard,NonStandard}.{serial,mpi2}` | `accuracy/test_gauge_growth.cpp` (215) · `LongGaugeGrowth` | Over ten periods with R2, collocated, the largest gauge-residual norm in the last period is at most 1.05 times the largest in the first; for the exact discrete gauge wave the first norm equals its closed form and the ratio equals 1 to `1e-12`. | self-consistency; exact lattice value | `long`, `mpi` | 3.5 / 2.5, 6.4 / 4.0 |
| `chdr.solver.long.GaugeGrowth.StaggeredRecord.{serial,mpi2}` | `accuracy/test_gauge_growth.cpp` (215) · `LongGaugeGrowth.StaggeredRecord` | Writes the gauge-residual history of the discrete gauge wave in the staggered reading; it asserts only finite norms and the final identities. | regression record (prints only) | `record`, `mpi` | 2.5 / 2.1 |

#### Gauge-wave cancellation and level equivalence

`accuracy/test_levels.cpp` loads the exact discrete gauge wave of `accuracy/Waves.h`; for this
wave R2 and R2Prime give zero E and B, and R1 gives a closed-form E. The test
divides the largest field error by the largest sampled
\f$\lvert D_c\phi\rvert\f$. `accuracy/test_equivalence.cpp` compares R2 and R2Prime
bit by bit. Run them with
`ctest --test-dir build -R '^chdr\.solver\.(levels|equivalence|gauge)\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.levels.{serial,mpi2}` | `accuracy/test_levels.cpp` (282) · `Levels` (2 tests) | Over 128 steps of an axial and an oblique gauge wave, the normalized E and B errors of R1, R2 and R2Prime stay at most `1e-12`. | exact lattice value | `unit`, `mpi` | 2.0 / 1.8 |
| `chdr.solver.equivalence.{serial,mpi2}` | `accuracy/test_equivalence.cpp` (230) · `LevelEquivalence` (2 tests) | R2 and R2Prime on separate containers give bitwise equal histories, A, E and B after every one of 60 solves of the sourced wave. | self-consistency (bitwise) | `unit`, `mpi` | 1.7 / 1.6 |
| `chdr.solver.gauge.{ObliqueStandard,ObliqueNonStandard}.{serial,mpi2}` | `accuracy/test_levels.cpp` (282) · `GaugeCancellation.Oblique*` | The same rule over ten periods of an oblique gauge wave on 32 by 32 by 32 (Standard) or 32 by 32 by 48 (NonStandard) cells. | exact lattice value | `unit`, `mpi` | 3.5 / 2.7, 8.4 / 4.8 |
| `chdr.solver.gauge.AxialNonStandardStable.{serial,mpi2}` | `accuracy/test_levels.cpp` (282) · `GaugeCancellation.AxialNonStandardStable` | The same rule for an axial NonStandard gauge wave at safety factor 0.98 over 640 steps. | exact lattice value | `unit`, `mpi` | 3.6 / 2.8 |
| `chdr.solver.gauge.AxialNonStandardBoundaryRecord.{serial,mpi2}` | `accuracy/test_levels.cpp` (282) · `GaugeCancellation.AxialNonStandardBoundaryRecord` | The axial case at the stability bound (\f$S=1\f$): prints the normalized E and B and the z-parity projection; it asserts only finite values and the final identities. | regression record (prints only) | `unit`, `mpi` | 3.6 / 2.9 |

#### Dispersion

`accuracy/test_dispersion.cpp` starts one travelling mode of \f$A_x\f$, projects the
evolved array on that mode after every step for one period, and compares the
mean phase advance per step with the discrete dispersion relation
\f$\Omega\Delta t=2\arcsin\big(\tfrac{\Delta t}{2}\sqrt{S_z(c_x+c_y)+c_z}\big)\f$,
\f$c_d=(2\sin(k_dh_d/2)/h_d)^2\f$, with \f$S_z=1\f$ for Standard. All cases use
R1 and the collocated reading. Run them with
`ctest --test-dir build -R '^chdr\.solver\.(record\.)?dispersion\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.dispersion.{serial,mpi2}` | `accuracy/test_dispersion.cpp` (468) · `Dispersion` (2 tests) | For 19 modes (Standard \f$N=32\f$, NonStandard \f$N_z=24\f$, two or three safety factors), the measured phase per step equals the discrete relation to `1e-12`, and the NonStandard axial phase velocity at \f$S=1\f$ equals 1; it writes 19 rank records. | exact lattice value | `unit`, `mpi` | 2.4 / 2.2 |
| `chdr.solver.record.dispersion.serial` | `accuracy/test_dispersion.cpp` (468) · `RecordDispersion` (2 tests) | The same rule on 37 finer cases (Standard \f$N=64\f$, NonStandard \f$N_z=24,48,96\f$); writes one phase-velocity record per case. | exact lattice value; regression record | `long` | 44.4 |
| `chdr.solver.record.dispersion.mpi2` | `accuracy/test_dispersion.cpp` (468) | The same 37 cases on two ranks. | exact lattice value; regression record | `long`, `mpi` | 23.7 |

#### Co-moving reconstruction

`accuracy/test_comoving.cpp` loads the potentials of a charge distribution
that moves rigidly along z at \f$\gamma=118.417071\f$
(`accuracy/ComovingPotentials.h`) and calls `reconstructEB()` once, without
time stepping. Run it with
`ctest --test-dir build -R '^chdr\.solver\.comoving\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.comoving.{serial,mpi2}` | `accuracy/test_comoving.cpp` (330), `accuracy/ComovingPotentials.h` (429) · `Comoving` (7 tests) | For one mode and a Gaussian bunch train, the measured \f$L^2\f$ and maximum errors of the reconstructed \f$E_z\f$ and \f$E_x\f$ equal the predictions of the exact difference symbols to relative `1e-9`, and for the bunch train also their leading-order series to 0.10, for R1, R2, R2Prime and the staggered reading. | exact lattice value; continuum analytic | `unit`, `mpi` | 3.1 / 2.8 |

#### Homogeneous dielectric

These entries test `ChdrSolver` with `MaterialFormulation::Homogeneous`, the
update for one uniform relative permittivity \f$\varepsilon\ge1\f$. Most medium
suites live in the same source files as the vacuum suites. The reduction and
the retained medium/vacuum pairs are listed below. Run the short entries with
`ctest --test-dir build -R '^chdr\.solver\.medium\.' -LE 'long|record' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.medium.Validity.{serial,mpi2}` | `accuracy/test_medium_guard.cpp` (110) · `MediumValidity` | Five invalid material rows (one bad cell, NaN, \f$\varepsilon<1\f$, \f$\alpha\ne1\f$, NonStandard) throw from `validateMaterialUpdate`, and the stable step for \f$\varepsilon=1,2.13,4\f$ equals \f$\sqrt{\varepsilon/\sum_d h_d^{-2}}\f$ to `1e-15`. | refusal; exact lattice value (bound) | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.medium.Guard.{serial,mpi2}` | `accuracy/test_medium_guard.cpp` (110) · `MediumGuard` | The `ChdrSolver` constructor refuses the invalid rows on every rank and accepts the valid ones, and the vacuum monitors refuse a medium. | refusal | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.medium.Equivalence.{serial,mpi2}` | `accuracy/test_equivalence.cpp` (230) · `MediumEquivalence` | At \f$\varepsilon\equiv1\f$ the Homogeneous update gives bitwise the same potentials, E and B as the vacuum `ChdrSolver` at each of 256 steps, for R1, R2, R2Prime and the staggered reading. | regression record (bitwise) | `unit`, `mpi` | 2.4 / 2.1 |
| `chdr.solver.medium.Manufactured.{serial,mpi2}` | `accuracy/test_manufactured.cpp` (329) · `MediumManufactured` | With physical sources \f$\rho=\varepsilon^2s_0\f$, \f$J_d=\varepsilon s_d\f$, the potentials follow a discrete three-mode history to `1e-12` over 256 steps for \f$\varepsilon=2.13,4\f$; four wrong source conventions miss by at least `1e-3`. | exact lattice value | `unit`, `mpi` | 6.3 / 4.3 |
| `chdr.solver.medium.Dispersion.{serial,mpi2}` | `accuracy/test_dispersion.cpp` (468) · `MediumDispersion.RankCases` | The phase per step of 20 single modes (\f$\varepsilon=2.13,4\f$, \f$N=32\f$) equals \f$2\arcsin((\Delta t/2)\sqrt{K^2/\varepsilon})\f$ to `1e-12`; writes 20 rank records. | exact lattice value | `unit`, `mpi` | 2.6 / 2.3 |
| `chdr.solver.medium.Source.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204) · `MediumSource` (2 tests) | A driven Lorenz-gauge wave at \f$\varepsilon=2.13\f$ reaches E and B orders of at least 1.8 on (32, 64) in both readings. | continuum analytic; one against two ranks | `unit`, `mpi` | 10.1 / 4.5 |
| `chdr.solver.medium.Convergence.{Collocated,Staggered}.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204) · `MediumConvergence` | Six source-free plane waves at speed \f$1/n\f$ reach E and B orders of at least 1.8 on (32, 64); the \f$N=32\f$ run is replayed on one rank. | continuum analytic; one against two ranks | `unit`, `mpi` | 35.4 / 18.0, 42.2 / 17.8 |
| `chdr.solver.medium.long.Dispersion.{serial,mpi2}` | `accuracy/test_dispersion.cpp` (468) · `MediumDispersionLong` | The dispersion rule of `MediumDispersion` at \f$N=64\f$. | exact lattice value | `long`, `mpi` | 29.2 / 13.6 |
| `chdr.solver.medium.record.Dispersion.{serial,mpi2}` | `accuracy/test_dispersion.cpp` (468) · `MediumDispersionRecord` | Prints phase-error-per-wavelength records for 48 cases (\f$N=16\f$ to 128, three directions, two step rules); it asserts only a nonzero amplitude. | regression record (prints only) | `record`, `mpi` | 659.5 / 385.5 |
| `chdr.solver.medium.long.Convergence.{Collocated,Staggered}.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204) · `MediumConvergenceLong` | The six plane-wave ladders on \f$N=16\f$ to 128 with orders at least 1.8 on (32, 64) and (64, 128). | continuum analytic; one against two ranks | `long`, `mpi` | 635.5 / 361.0, 589.0 / 321.3 |
| `chdr.solver.medium.long.Source.{Collocated,Staggered}.{serial,mpi2}` | `accuracy/test_convergence.cpp` (204) · `MediumSourceLong` | The driven-wave ladder on \f$N=16\f$ to 128 with orders at least 1.8 on both pairs. | continuum analytic; one against two ranks | `long`, `mpi` | 65.6 / 37.1, 62.3 / 32.2 |
| `chdr.solver.medium.long.anisotropic.Fields.mpi2` | `accuracy/test_convergence.cpp` (204) · `MediumAnisotropic.Fields` | At \f$\varepsilon=3.7\f$, both R2 readings evolve the source-free mode \f$2\pi(-1,2,3)\f$ on 15 by 18 by 20 cells and three successive doublings, split along y at safety 0.9. E and B orders are at least 1.8 on the two finest pairs (Gauss too above `1e-12`); each level is finite and agrees with a one-rank replay to `1e-13` per cell and `1e-12` in reductions. | continuum analytic; one against two ranks | `long`, `mpi` | 142.8 |
| `chdr.solver.medium.anisotropic.Phase.mpi2` | `accuracy/test_dispersion.cpp` (468) · `MediumAnisotropic.Phase` | On the finest 120 by 144 by 160 medium mesh, the discrete single-root mode \f$2\pi(-1,2,3)\f$ at \f$\varepsilon=3.7\f$ and safety 0.9 has measured phase per step within relative `1e-12` of the independent symbol and a one-rank replay. | exact lattice value; one against two ranks | `unit`, `mpi` | 50.9 |

The following pairs retain equivalent numerical cases. The names omit the
common `chdr.solver.` prefix; each pair has `serial` and `mpi2` variants, and
the vacuum entry can contain additional cases.

| Medium entry | Vacuum entry | Matching cases |
|---|---|---|
| `medium.Dispersion.*` | `dispersion.*` | Standard modes at \f$N=32\f$ |
| `medium.long.Dispersion.*` | `record.dispersion.*` | Standard modes at \f$N=64\f$ |
| `medium.Source.*` | `convergence.Standard.Sourced.R2.*`, `convergence.staggered.*` | sourced R2 ladders in the two readings |
| `medium.long.Source.Collocated.*` | `long.Convergence.Standard.*` | sourced collocated R2 ladder |
| `medium.long.Source.Staggered.*` | `long.staggered.*` | sourced staggered R2 ladder |
| `medium.long.TimeStep.*` | `long.timestep.StandardBounded.*`, `long.timestep.AnisotropicBounded.*` | bounded random-history runs on the two Standard grids |

This reduction follows from the homogeneous potential equations
[chew2014generalizedgauge, section 2, Eqs. (11)–(13)]:
[`HomogeneousUpdate`](../core/solver/formulation/HomogeneousUpdate.h) invokes
the vacuum kernel at \f$\tau=\Delta t/\sqrt\varepsilon\f$ with source
\f$(\rho/\varepsilon,\mathbf J)\f$. With the corresponding scaled steps and
wave data, the cases above give the same phases per step, normalized errors
or envelope ratios (a deduction from the reduction, also observed in the
baseline records). Both sides are retained deliberately: the medium cases
exercise the material adapter, while the vacuum entries retain direct
inherited-kernel coverage and their additional NonStandard, R1, R2Prime and
rank-record cases.

### `mur/`: Mur faces and open boxes

`test-chdr-solver-mur` runs the following cases.

These entries test the Mur faces of `ChdrSolver` on boxes with one or more
nonperiodic axes, in vacuum and in a homogeneous dielectric with matched Mur
speed: the face description and the Mur speed, the reflection coefficient
against the discrete theory of Mur's condition, the fields on the outermost
layer and at edges and corners, long-run growth, and one against two ranks.
Run the short entries with
`ctest --test-dir build -R '^chdr\.solver\.(mur|open)\.' -LE 'long|record' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.mur.faces.{serial,mpi2}` | `mur/test_mur_faces.cpp` (81) · `MurFaces` (2 tests) | Lower-face kinds follow the layout, all face kinds and speeds survive `initialize()`, NonStandard is refused on layouts with a Mur axis, and the matched and physical Mur speeds at \f$\varepsilon=2.13\f$ are exact. | refusal; exact lattice value (speed) | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.mur.medium.{serial,mpi2}` | `mur/test_mur_medium.cpp` (139) · `MurMedium` (2 tests) | In an all-Mur box, Homogeneous at \f$\Delta t\f$ equals the vacuum kernel at \f$\Delta t/\sqrt\varepsilon\f$ bit for bit over 256 steps; a test-only kernel speed leaves step, face kinds and speeds unchanged. | regression record (bitwise); self-consistency | `unit`, `mpi` | 2.3 / 2.0 |
| `chdr.solver.mur.reflection.{serial,mpi2}` | `mur/test_mur_reflection.cpp` (181) · `MurReflection.ExactTwoWaveRows` | After 30 steps from an exact two-wave state, the fitted reflection coefficient and the near-face cells match the discrete Mur prediction to `1e-11` for 13 rows (vacuum, \f$\varepsilon=2.13\f$, anisotropic cells); a perturbed speed and the old halo order miss. | exact lattice value; one against two ranks | `unit`, `mpi` | 29.6 / 17.3 |
| `chdr.solver.mur.field-reflection.{serial,mpi2}` | `mur/test_mur_field_reflection.cpp` (116) · `MurFieldReflection` | TE \f$E_y\f$ and TM averaged \f$B_y\f$ near the face match the incident-plus-reflected oracle to `1e-10`, with the correct signs. | exact lattice value; one against two ranks | `unit`, `mpi` | 1.9 / 1.8 |
| `chdr.solver.mur.refinement.serial` | `mur/test_mur_refinement.cpp` (145) · `MurReflectionRefinement.CentrePlaneOrder` | Without a solver, the discrete Mur reflection converges to the continuum value with order in [1.9, 2.1] for 11 rows. | continuum analytic (oracle only) | `record` | 1.6 |
| `chdr.solver.mur.records.serial` | `mur/test_mur_refinement.cpp` (145) · `MurReflectionRefinement.CodeConfirmedRows` | Without a solver, prints 117 reflection records (discrete and continuum coefficients); asserts nothing. | regression record (prints only) | `record` | 1.6 |
| `chdr.solver.mur.outer-layer.{serial,mpi2}` | `mur/test_mur_outer_layer.cpp` (217) · `MurOuterLayer` | On the outermost layers of open axes, E, averaged B and raw B of a polynomial fixture match their analytic values to `1e-13` in both readings with R2; zero ghosts miss by at least 0.1. | exact lattice value; one against two ranks | `unit`, `mpi` | 1.6 / 1.6 |
| `chdr.solver.mur.families.{serial,mpi2}` | `mur/test_mur_families.cpp` (199) · `MurEdgeCornerFamilies` (2 tests) | After 3 steps, the potentials in the causal region of a Mur edge or corner equal an exact sum of lattice plane waves to `1e-13` for 72 fixtures; the old finishing order must miss by at least `1e-3` on the mixed edge and on two ranks, and passes for the serial corner-zero control. | exact lattice value; one against two ranks | `unit`, `mpi` | 1.9 / 1.9 |
| `chdr.solver.mur.stability.serial` | `mur/test_mur_stability.cpp` (219) · `MurStability.InnerDataEnvelope` | For 16 open-box cases over 10000 steps, the late maximum of random potentials is at most twice the early maximum. | self-consistency (envelope bound) | `long` | 43.0 |
| `chdr.solver.mur.stability.mpi2` | `mur/test_mur_stability.cpp` (219) | Four of the cases for 1000 steps on two ranks, with the same rule and a one-rank replay to `1e-13`. | one against two ranks; self-consistency | `long`, `mpi` | 3.3 |
| `chdr.solver.mur.stability-control.serial` | `mur/test_mur_stability.cpp` (219) · `MurStability.MismatchedSpeedControl` | With a mismatched Mur speed in a dielectric, the late maximum is at least \f$10^6\f$ times the early maximum (negative control). | self-consistency (negative control) | `long` | 5.2 |
| `chdr.solver.open.beam-ranks.mpi2` | `mur/test_open_beam.cpp` (203) · `OpenBeam.ReducedRankWitness` | A 300-step beam run in an all-Mur 40 by 80 by 200 box equals a one-rank replay to `1e-13`, and its face Fourier sums to `1e-12`. | one against two ranks | `long`, `mpi` | 71.2 |
| `chdr.solver.open.beam-full.mpi2` | `mur/test_open_beam.cpp` (203) · `OpenBeam.FullBoxAgainstPeriodicWitness` | The reflection coefficient of the central plane-wave part of a Gaussian beam in a 40 by 160 by 400 all-Mur box differs from a transversely periodic witness by at most `1e-4`. | self-consistency (beam against periodic witness) | `long`, `mpi` | 450.9 |
| `chdr.solver.open.record.gauge` | `mur/test_open_gauge_records.cpp` (156) · `OpenGaugeRecords` | Prints the gauge and Gauss residuals at a Mur face next to the plane-wave prediction; asserts nothing. | regression record (prints only) | `record` | 1.8 |
| `chdr.solver.open.record.zero-ghost` | `mur/test_mur_outer_layer.cpp` (217) · `MurOuterLayerRecords` | Prints the raw-B error at an open face with zero ghosts at four resolutions; asserts nothing. | regression record (prints only) | `record` | 1.6 |
| `chdr.solver.open.record.all-cell-drift` | `mur/test_mur_stability.cpp` (219) · `MurStabilityRecords` | Prints the envelope ratio of random data on all cells over 10000 steps; asserts nothing. | regression record (prints only) | `record` | 5.2 |
| `chdr.solver.mur.anisotropic.mpi2` | `mur/test_mur_reflection.cpp` (181) · `MurReflection.AnisotropicMedium` | Two anisotropic reflection rows at \f$\varepsilon_r=3.1\f$ (propagating and evanescent): potential and reflection errors at most `1e-11`; the propagating row also checks TE and TM field errors to `1e-10` and their coefficients to `1e-9`. Two ranks agree with a one-rank replay to `1e-13` per cell and `1e-12` in projections. | exact lattice value; one against two ranks | `unit`, `mpi` | 1.7 |

## `core/solver/formulation`: O1-VS

The executable `test-chdr-formulation` tests the O1-VS material formulation of
`ChdrSolver`, the update for dielectric interfaces in the staggered
reading. Each entry runs all tests of the suites `O1VS`, `ScalarStiffnessBound`,
`CoupledStiffnessBound`, `CoupledTransverseBound`, `CoupledEffectiveSource`, `Smoothing`,
`SmoothingResiduals` and `PlateStack`, which have the eight rows below. Run it with
`ctest --test-dir build -R '^chdr\.solver\.formulation\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_o1vs_regression.cpp` (332) · `O1VS` (8 tests) | At \f$\varepsilon\equiv1\f$ O1-VS gives the vacuum staggered R2 step bit for bit over 256 steps in a periodic and in a Mur box, at \f$\varepsilon=2.13\f$ it matches Homogeneous to `1e-13` in a periodic box and, with `MurSpeed::local()`, in a Mur box, invalid configurations are refused, and the harmonic face mean of large values stays finite. `ChdrSolver::o1vsOperator` gives \f$\chi\f$ and its reciprocal with the bits of the update's expressions for \f$\alpha = 1\f$ and \f$\alpha = 2\f$ and the views of the requested potential level and of the owner's face fields, and it refuses a solver without O1-VS and a potential level on another layout or with a halo of two cells. | regression record (bitwise); refusal | `formulation`, `unit`, `mpi` | 1.8 / 1.7 |
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_scalar_bound.cpp` (447) · `ScalarStiffnessBound` (3 tests) | The cellwise bound \f$d\f$ of the scalar stiffness with the projected face permittivity. \f$\phi^TG^TMG\phi\le\kappa^2\sum_{\mathbf i}d_{\mathbf i}\phi_{\mathbf i}^2\f$ for random vectors on three maps with cut cells, and equality to `1e-13` for the harmonic face permittivity and \f$\phi=(-1)^{i+j+k}/\varepsilon\f$. The values of \f$d\f$ in every cell agree with their closed form to `1e-10` for a slab with both sides inside a cell. \f$d\f$ has the bits of \f$\varepsilon\f$ in every cell of a map without a cut cell and in the two outermost layers of an open grid. | closed form; inequality | `formulation`, `unit`, `mpi` | — |
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_scalar_bound.cpp` (447), `../../material/CoupledProblem.h` (71) · `CoupledStiffnessBound` (3 tests) | The cellwise bound \f$d\f$ of the scalar stiffness with the coupled permittivity matrix M of cut cells. \f$\phi^TG^TMG\phi\le\kappa^2\sum_{\mathbf i}d_{\mathbf i}\phi_{\mathbf i}^2\f$ for eleven vectors, three bodies and every split axis. \f$d\f$ has the bits of \f$\varepsilon\f$ in every cell for a slab on cell faces and in the two outermost layers of an open grid. For a law with one black and one white factor that share a cell face, and with a permittivity and a diagonal of M that differ from cell to cell, \f$d\f$ equals the matrix product of its definition to `1e-12` in every allocated cell. This is checked for each of the six shared cell faces, for eigenvalues of both factors above and below one, and with the black cell beside a periodic seam and beside the rank seam of each axis. | definition as a product of small matrices; inequality | `formulation`, `unit`, `mpi` | — |
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_transverse_bound.cpp` (123) · `CoupledTransverseBound` (3 tests) | A periodic transverse mode attains the bound \f$\beta_T=5/4\f$ for prescribed factors of both colors. On three layers along an open axis, the estimate after 32 products agrees with the value from the two eigenvalues of the comparison on those layers. Both comparisons have tolerance `1e-13`. One invalid component on the last rank stops every rank. | closed form, refusal | `formulation`, `unit`, `mpi` | — |
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_coupled_source.cpp` (156) · `CoupledEffectiveSource` (1 test) | All four source components of one black block for spacings 1, 2 and 4. One placement needs the ghost at the intersection of a rank boundary and a periodic boundary. The gradient reaches ten cell faces outside the block, also on a rank without a factor or in the layer next to a Mur row. Each term adds to a given source. A zero that no term changes keeps its sign. A second call checks reuse of the field. | closed form | `formulation`, `unit`, `mpi` | — |
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_smoothing.cpp` (613) · `Smoothing` (15 tests) | The selection of the treatment `Diagonal` through `ChDRSimulationManager`, on 16 × 8 × 8 rectangular cells with a slab. With the tag `Disabled`, and with `Diagonal` for a slab whose sides lie on cell faces, the owner, the face permittivities and the time step have the bits of a run without a tag. For a slab normal to each of the three axes with one side at 0.3 of a cell, the scalar bound of the solver agrees with its closed form to `1e-5` (the reconstruction samples at \f$1-10^{-6}\f$ of the distance from the cell center), `maxStableTimeStep()` is the vacuum bound divided by the square root of the bound, and the owner allocates what the owner of `Disabled` allocates. With the gauge parameter \f$\alpha=5/4\f$ the bound is the closed form divided by \f$\alpha\f$. With `GaugeCoefficient::RaisedForStability` and \f$\alpha=11/10\f$, for a slab of the permittivity 3.96 in the vacuum and one of the permittivity 5 in a medium of the permittivity 5/4, the cut layer whose centers lie outside the slab has the gauge coefficient \f$\chi=d\f$ of its closed form to `1e-5`, every other cell and ghost keeps the bits of the uniform \f$\chi^{-1}\f$ (also the second cut layer of the slab in the medium, whose \f$d\f$ lies between \f$\alpha\varepsilon\f$ and \f$\alpha\varepsilon^2\f$), the largest local gauge parameter is \f$d\f$ over the square of the outer permittivity, the scalar bound is one up to rounding and the time-step bound is that of the vacuum. If no cell needs a raise (a slab on cell faces, or \f$\alpha=2\f$ above the largest \f$d/\varepsilon^2\f$), the solver has the bits of the uniform coefficient. `Homogeneous` refuses the policy, and O1-VS refuses a value that is no policy. A sheet inside one cell layer gives flagged cells, no cut cell and the bits of `Disabled`. Without a vacuum cell both bounds are one. A value of a bound that is NaN, infinite, zero or negative in one cell is refused on every rank. A solver whose inherited time step exceeds its bound refuses `markHistoryLoaded()`, `evaluateInitialFields()`, `step()` and `solve()` and accepts a step from `setSafetyFactor()`. In a box with Mur faces 60 of the 64 cut cells lie in the three outermost layers and stay unsmoothed. With `RaisedForStability` and the cut cells in the first layer inside that margin, exactly the four vacuum cells below them are raised, in the innermost layer of the margin; every other cell and ghost keeps the bits of the uniform \f$\chi^{-1}\f$, which includes the cut cells and the two outermost layers of every axis. A slab inside the three outermost layers gives the bits of `Disabled`. A permittivity below one that only the interface reconstruction meets is refused, also if all cells that it cuts lie in the unsmoothed outer layers. With `TwoColor`, a cut on an odd periodic grid is refused and an uncut map still gives the harmonic fields. A plane through cell centers can change B without a factor. The test distinguishes normal and tangential components of a shifted slab and checks the refusal of pointwise access. For the ellipsoid both bounds and the step of the solver agree with the estimates for the coupled matrix, with each gauge policy. | closed form; regression record (bitwise); refusal | `formulation`, `unit`, `mpi` | — |
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_smoothing_residuals.cpp` (534) · `SmoothingResiduals` (9 tests) | O1-VS with `Diagonal` and with `TwoColor` keeps the gauge residual and the Gauss residual at rounding, and both potential invariants at their start values. Every residual is formed from the products \f$MA\f$ and \f$ME\f$ of the law that the solver evolves, so one measurement serves both treatments. The start has a random vector potential, equal at both start levels, and the scalar potential that makes the gauge residual zero at the first two levels (deduction from [chew2014generalizedgauge, Eqs. (15)–(17)] in the file). A shifted slab and a ball of the permittivity 4 in a periodic box of 24 × 16 × 32 rectangular cells, 200 solves at 0.98 of `maxStableTimeStep()`: both residuals stay below the machine epsilon times 8 terms times 201, relative to the sum of the magnitudes of their terms, the two invariants of `potentialEnergy()` change by less than the same multiple of the machine epsilon times the sum of the magnitudes of theirs at the start, and the largest potential stays below \f$10^6\f$ times its start value. The upper side of the slab cuts the first cell layer of the second rank. With `Diagonal` the same slab at 0.98 of the vacuum bound exceeds this limit, which shows that the reduced bound is needed. A ball in a box of \f$32^3\f$ cells with Mur faces, 8 solves: both residuals stay at rounding in the cells that lie at least 10 layers inside every face of the box. With `GaugeCoefficient::RaisedForStability` and the start that is compatible with the raised coefficient, the same three runs keep both residuals at rounding; the two periodic ones of `Diagonal` run at 0.98 of the vacuum bound, at which the slab grows with the uniform coefficient. The slab runs once more with \f$\alpha=5/4\f$. With `TwoColor` the slab and the ball run with both gauge coefficients, the ball with the uniform one at \f$\alpha=5/4\f$, and the ball in the box with Mur faces runs with both. Every one of these runs has a coupled action, and on two ranks each rank owns cells with a factor. With the raised coefficient its time-step bound is that of the vacuum divided by \f$\sqrt{\beta_T}\f$. The start that is compatible with \f$\chi=\varepsilon^2\f$, loaded into a solver with the raised coefficient, has the gauge residual \f$(1-\chi/\varepsilon^2)D^-MA\f$ in every cell to the machine epsilon times 8, and its largest magnitude exceeds \f$10^{-3}\f$ of its terms. | exact discrete identity | `formulation`, `unit`, `mpi` | — |
| `chdr.solver.formulation.o1vs.{serial,mpi2}` | `test_plate_stack.cpp` (292) · `PlateStack` (2 tests) | A standing wave in a periodic stack of plates of permittivity 4 in vacuum [orfanidis2016ElectromagneticWavesAntennas, Eqs. (6.3.13), (6.3.14)]. Both sides of a plate keep their fractional offset on refinement. For plates normal to x, from 32 to 64 cells, the maximum error of \f$A_y\f$ after about two time units falls with the order 2 to within 0.1 for `Diagonal` and with an order below 1.5 for `Disabled`. `Diagonal` has the smaller error on both meshes. For plates normal to \f$(1,2,0)\f$, rank zero prints the relative maximum error of \f$B_z\f$ at least 1/16 of a period from the dielectric interfaces. From 64 to 128 cells along each of x and y the order must be at least 1.7 for `TwoColor` and at most 1.4 for `Diagonal` and `Disabled`. `TwoColor` must have the smallest error on both meshes, though its error and that of `Diagonal` are close at 64. The two meshes do not establish an asymptotic order. | analytic continuum solution | `formulation`, `unit`, `mpi` | — |

## `opt-in/diagnostics`: monitors, probe, energy and spectral flux

These tests check the residual monitors, the Gauss formula check, the Fourier
probe, the potential invariant, the measurements with a coupled permittivity
matrix, the spectral flux and the compensated sums of
`opt-in/diagnostics/`. One executable, `test-chdr-diagnostics`, holds all
suites. `chdr.diagnostics.probe.ranks` runs
the long probe test on one and on two ranks through `compare_probe_ranks.py`
and compares the two output files. Run them with
`ctest --test-dir build -R '^chdr\.diagnostics\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.diagnostics.energy.mpi2` | `test_interface_energy.cpp` (170) · `InterfaceEnergy` (3 tests) | An O1-VS slab (\f$\varepsilon_r=2.13\f$) evolves random histories for 50 solves, split across the slab face and along it: the vector and scalar potential invariants drift by at most `1e-12`, histories are bitwise equal to a one-rank replay, and energy records agree within `1e-14`. `alignedFieldEnergy` refuses a `MaterialOwner` that is not the one of an O1-VS solver, derives no field of the refused owner, and does not examine the owner of a solver without O1-VS. | one against two ranks; self-consistency; refusal | `unit`, `mpi` | 1.6 |
| `chdr.diagnostics.coupled-measurements.{serial,mpi2}` | `test_coupled_measurements.cpp` (824), `../../core/material/CoupledProblem.h` (71) · `CoupledMeasurements` (5 tests) | The measurements with the coupled permittivity matrix \f$M\f$ of a tilted slab, an ellipsoid and a shifted slab in a periodic box, and of a tilted slab in a box with an open z axis, each with every split axis. No solver runs. For the residuals and the invariants the fields are \f$M^{-1}\mathcal D\f$ of a random \f$\mathcal D\f$, and the gauge coefficient is a stored field that changes from cell to cell. The residual of Gauss's law and the gauge residual vanish to `1e-12` of their largest scale, a charge that is added to one cell returns with a negative sign, and both scales equal their definition. The six sums of `energyDetail::coupledSums()` equal the parts by region that the test forms, and `alignedEnergyDetail::coupledSum()` of two random fields equals the inner products of the test, to `1e-12`. For a matrix without a factor in a box with three open axes, with random potentials and the uniform gauge coefficient, the product of `potentialProduct()` has the bits of \f$B_da_d\f$ in every allocated cell, the six sums equal those of `energyDetail::Reduction`, the gauge residual equals the pointwise formula, and `solver::staggeredDivergence()` equals its definition with its sign. For the projected face permittivity of `Diagonal` with the ellipsoid in a periodic box, a law without a factor, the six sums of `energyDetail::coupledSums()` equal those of `energyDetail::Reduction`, and the map has at least one edge whose region one of the four cell faces at the edge alone decides. On two ranks with the split along x, one rank has no factor of the shifted slab. | self-consistency; against the diagonal law | `unit`, `mpi` | — |
| `chdr.diagnostics.monitors.{serial,mpi2}` | `test_monitors.cpp` (252) · `ChdrMonitors` (5 tests) | On rough data with Nyquist content, the normalized divergence and Faraday residuals stay at most `1e-12`, a planted E error is detected, the continuity residual matches a planted value \f$p\f$ (maximum \f$\lvert p\rvert\f$, L2 norm \f$\lvert p\rvert\sqrt{960}\f$, signed cell values) to `1e-12` of its scale, and wrong call order is refused. | exact lattice value (identities); refusal | `unit`, `mpi` | 1.7 / 1.7 |
| `chdr.diagnostics.monitor-records.{serial,mpi2}` | `test_monitor_records.cpp` (138) · `ChdrMonitorRecords` (3 tests) | The normalized mismatch between the Gauss defect and its discrete formula is at most `1e-12`, and the report keeps this mismatch and the L2 norm of the defect after the live source changes. `gaussDefect` with the retained source gives the defect of the report bit for bit, collocated and staggered (Standard, R2). | exact lattice value; self-consistency | `unit`, `mpi` | 1.7 / 1.6 |
| `chdr.diagnostics.probe.{serial,mpi2}` | `test_probe.cpp` (284) · `FourierProbe` (6 tests) | `FourierProbe` refuses invalid input, its phase equals an integer reference to `2e-15` at steps near \f$2^{52}\f$, Hann weights match \f$\sin^2(\pi n/N)\f$, (two ranks) an unowned box fails on all ranks, and a current channel after the solve \f$n\f$ holds the source written before this solve, with its time label, to `1e-14` of the term sum. | exact lattice value; refusal | `unit`, `mpi` | 1.6 / 1.7 |
| `chdr.diagnostics.mur-layer-refusals.serial` | `test_mur_layer.cpp` (46) · `MurLayer` | E, B, raw-B and current probe boxes on Mur faces and the monitors on a Mur layout throw; a box one cell inside and a \f$\Phi\f$ box on the face do not. | refusal | `unit` | 1.6 |
| `chdr.diagnostics.probe_wiring.{serial,mpi2}` | `test_probe_full.cpp` (667) · `FourierProbeSpectra` (4 tests) | Channel labels and coordinates equal fixed tables, a staggered plane equals the finite-window closed form to `1e-12` of its scale, and probes on an evolved mode equal the discrete samples. | exact lattice value | `unit`, `mpi` | 1.8 / 1.7 |
| `chdr.diagnostics.probe.ranks` | `compare_probe_ranks.py` (128) | Runs `FrozenGatesAndNaNGhosts` on one and two ranks; all 17292 complex outputs agree to `1e-14` of the scale. | one against two ranks | `unit`, `probe`, `mpi` | 5.7 |
| `chdr.diagnostics.spectral-flux.{serial,mpi2}` | `test_spectral_flux.cpp` (449) · `SpectralFlux` (4 tests) | Hand-made records of a sampled plane wave with free complex amplitudes give both terms of `spectralFlux` to `1e-13` of their absolute sums, for three normals, both orientations and a reversed cell order. Other half-step labels, a missing channel or layer, other component positions and the collocated reading are refused, and `subtract` gives the exact difference and refuses other frequencies or another cell order. An O1-VS solver (\f$\varepsilon_r=2.13\f$, R2, staggered) evolves a lattice plane wave over two periods; on three cross-sections both terms equal the lattice value to `1e-14`, and the flux at an empty frequency bin is below `1e-28` of the absolute sums. On two ranks the two layers of the cross-section normal to x lie on different ranks. | exact lattice value; refusal | `unit`, `mpi` | 1.6 / 1.7 |
| `chdr.diagnostics.compensated-sums.serial` | `test_compensated_sums.cpp` (44) · `CompensatedSums` (2 tests) | The terms \f$1\f$, \f$10^{100}\f$, \f$1\f$, \f$-10^{100}\f$ give 0 in plain addition and exactly 2 in `CompensatedSums`. `merge` of two partial sums of these terms gives exactly 2, and a second slot keeps its own exact sum. | self-consistency (exact sum) | `unit` | 1.6 |

## `apps/vacuum-wave`: the vacuum-wave program and the field writer

These tests check `chdr-vacuum-wave` (a plane wave in a periodic vacuum box,
Standard update, one period) and the field writer `core/output/FieldOutput.h`,
which all three programs use. `test-chdr-vacuum` holds the GoogleTests; Python
scripts run the program, check its CSV output and, with ParaView's `pvpython`,
read its field files. Without `pvpython` the reader entries report a skip.
The oracle follows `fallahi2020mithra20fullwavesimulation`, Eqs. (3.6)–(3.20).
Run them with `ctest --test-dir build -R '^chdr\.vacuum\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.vacuum.unit.{serial,mpi2}` | `test_first_step.cpp` (331), `test_setup.cpp` (196), `test_diagnostics.cpp` (362), `test_policy.cpp` (136) · 22 tests | Initial histories and one solve match an independent host oracle to `1e-10`, the relative \f$L^2\f$ error against the continuum wave is at most 0.01, a 128-step scalar recurrence matches to `1e-12`, and domain errors and injected faults are refused on all ranks. The two-rank entry shuffles the test order with the same fixed seed on both ranks. | exact lattice value; continuum analytic; refusal | `unit`, `mpi` | 1.7 / 1.6 |
| `chdr.vacuum.output.{serial,mpi2}` | `output_fixture.cpp` (202), `read_output_fixture.py` (176) | A three-frame synthetic fixture written under a comma-decimal locale reads back through VTK and ParaView bit-exact, with exactly the owned cells and the series times. | exact lattice value (fixture formula) | `output`, `reader`, `mpi` | 5.7 / 5.0 |
| `chdr.vacuum.output.single` | `output_fixture.cpp` (211), `read_output_fixture.py` (209) | One rank writes three binary32 frames. VTK and ParaView read back every field component at the expected binary32 value. | exact lattice value (fixture formula rounded to binary32) | `output`, `reader` | — |
| `chdr.vacuum.output.failure.{piece,wrapper,series,nonfinite}` | `output_fixture.cpp` (202), `read_output_fixture.py` (176) | A publication failure or a NaN on one of two ranks reaches every rank and leaves a readable series of the earlier frame. | refusal | `output`, `reader`, `mpi` | 4.9, 4.9, 4.9, 4.9 |
| `chdr.vacuum.propagation` | `run_wave_checks.py` (132), `wave_checks.py` (99) | Three runs (coarse, fine, coarse on two ranks): CSV errors at most `1e-10`, phase speed within 0.002 of 1, relative \f$L^2\f$ errors at most 0.01 and 0.003 with coarse-to-fine ratio in [3, 5], two ranks equal to one rank within `1e-11`. | continuum analytic (second order); exact lattice value; one against two ranks | `integration`, `mpi` | 6.2 |
| `chdr.vacuum.cli` | `run_cli_checks.py` | YAML runs, including initialization-only and one-step output, accept IPPL options; missing or unknown input selectors and invalid YAML settings fail, including an excessive step count on two ranks. | refusal; smoke | `integration`, `mpi` | 21.3 |
| `chdr.vacuum.readback` | `verify_wave_output.py` (169) | The 15 field frames of `chdr.vacuum.propagation` read back with the expected extents and times, match the discrete fields to `1e-10` and the CSV errors to `1e-12`, and two ranks equal one rank within `1e-11`. | exact lattice value; continuum analytic; one against two ranks | `reader` | 5.4 |
| `chdr.vacuum.readback.partial` | `verify_partial_output.py` (70) | The zero-step and one-step outputs of `chdr.vacuum.cli` list exactly their frames and pass the frame checks. | exact lattice value; continuum analytic | `reader` | 4.5 |

## `apps/planar-interface`: the planar-interface program

These tests measure the reflection and transmission of a plane pulse at a
planar dielectric face with the functions of `apps/planar-interface/PlanePulse.h`,
and run the program `planar-interface` once. The expected values come from
`InterfaceOracles.h`: the exact lattice coefficients of the staggered Standard
scheme and the continuum Fresnel coefficients, both written independently of
the solver. Run the fast entries with
`ctest --test-dir build -R '^chdr\.interface\.(normal|smoke)' --output-on-failure`
and the Brewster entry with `ctest --test-dir build -R '^chdr\.interface\.long\.brewster$'`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.interface.normal` | `test_plane_interface.cpp` (164), `InterfaceOracles.h` (241) · `PlaneInterface.Normal` | A TE pulse at normal incidence onto \f$\varepsilon_r=2.13\f$: \f$r\f$ and \f$t\f$ equal the exact lattice values to `1e-11` and Fresnel to `5e-3`, the invariant drifts by at most `1e-12` and equals Yee's energy at the start. | exact lattice value; continuum analytic (Fresnel) | — | 2.5 |
| `chdr.interface.normal.mpi2` | `test_plane_interface.cpp` (164), `InterfaceOracles.h` (241) · `PlaneInterface.NormalSeam` | The same pulse and checks on two ranks with the rank seam on the material face. | exact lattice value; continuum analytic | `mpi` | 2.3 |
| `chdr.interface.long.brewster` | `test_plane_interface.cpp` (164), `InterfaceOracles.h` (241) · `PlaneInterface.Brewster` | A TM pulse at the Brewster angle onto \f$\varepsilon_r=2.13\f$: \f$r\f$ and \f$t\f$ equal the exact lattice values to `1e-11` and \f$\lvert r\rvert\le10^{-2}\f$ against the Fresnel zero. | exact lattice value; continuum analytic | `long` | 522.5 |
| `chdr.interface.long.oblique-dielectric.mpi2` | `test_plane_interface.cpp` (164), `InterfaceOracles.h` (241) · `PlaneInterface.ObliqueDielectricSeam` | A TM pulse from \f$\varepsilon_r=3.4\f$ at 18 degrees on two ranks: verifies that the rank seam lies on the material face, compares lattice reflection and transmission to `1e-11` and Fresnel coefficients to `1e-2`, and bounds the invariant drift by `1e-12`. | exact lattice value; continuum analytic; self-consistency | `long`, `mpi` | 174.7 |
| `chdr.interface.smoke` | `smoke.cmake` | A YAML half-space case gives the expected frames, energy rows and solve count. | smoke | `smoke` | 3.3 |

## `apps/interface-movies`: the interface-movies program

These tests check the starts of the eight movie cases of `interface-movies`,
the per-face Mur speeds of `MovieFaceSolver` and the two energy definitions at
load. Run them with
`ctest --test-dir build -R '^chdr\.interface\.movies\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.interface.movies.unit.{serial,mpi2}` | `test_movie_start.cpp` (144) · `Movies` (4 tests) | All eight starts pass their placement check and misplaced starts throw; with unit face speeds the potential \f$A_n\f$ after 48 steps equals that of the library manager exactly (maximum difference zero); the TE start loads the expected components and the TM histories have weighted divergence below `1e-13`. | self-consistency; regression record (exact numerical equality) | `unit`, `mpi` | 1.9 / 1.7 |
| `chdr.interface.movies.smoke` | `movies-smoke.cmake` (25) | Each of the eight cases runs four steps and writes 2 field frames and an energy row for state 4. | smoke | `smoke` | 13.3 |

## `../mesh`: the mesh example

These entries belong to the mesh example `mesh-1`, which the project received
with the code. `chdr.mesh.geometry` checks the geometry predicates and the YAML
input without an IPPL mesh; `verify_mesh_output.py` checks each `mesh-1`
output against an independent Cartesian description of the radiator and
compares the two rank counts. Run them with
`ctest --test-dir build -R '^chdr\.mesh\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.mesh.geometry` | `mesh/test_geometry.cpp` (322) | Prism and brick volumes to `1e-13`, point classification on the host and in a Kokkos reduction, refusal of degenerate shapes, and the parsing of `config.yaml`. | continuum analytic (volumes); refusal | — | 0.5 |
| `chdr.mesh.{serial,mpi2}` | `mesh-1` with `config.yaml` | Builds the prism radiator on one and on two ranks and writes the output that `chdr.mesh.compare` reads. | smoke (fixture setup) | `mpi` | 1.6 / 1.6 |
| `chdr.mesh.compare` | `mesh/verify_mesh_output.py` (392) | Cell values and the dielectric count match an independent description of the prism, and the two rank counts agree exactly in counts and checksum. | one against two ranks; exact lattice value | — | 0.2 |
| `chdr.mesh.brick.{serial,mpi2}` | `mesh-1` with `config-brick.yaml` | Builds the brick radiator on one and on two ranks. | smoke (fixture setup) | `mpi` | 1.6 / 1.6 |
| `chdr.mesh.brick.compare` | `mesh/verify_mesh_output.py` (392) | The same checks for the brick. | one against two ranks; exact lattice value | — | 0.2 |

## `1d`: the one-dimensional prototype

`chdr.1d.unittest` runs the 13 `unittest` methods of `../1d/test_chdr_1d.py`
against the one-dimensional spectral prototype `../1d/chdr_1d.py`, which the
project received with the code. The entry needs a Python with NumPy, SciPy and
Matplotlib (`CHDR_1D_PYTHON`); without them it reports a skip. Earlier results
depend on the exact bytes of both files, so change them only on purpose. Run
it with `ctest --test-dir build -R '^chdr\.1d\.' --output-on-failure`.

| Entry | Source (lines) · suite | What it checks | Reference | Labels | Time (s) |
|---|---|---|---|---|---|
| `chdr.1d.unittest` | `test_chdr_1d.py` (199) · `HalfSpaceTests` (13 methods) | Interface conditions and Maxwell's equations per mode to `2e-11`, radiated flux against the work on the electron to `2e-9`, vacuum fields against the Bessel solution to `2e-7`, zero radiation below threshold, and parameter refusals. | continuum analytic; refusal | `unit` | 1.0 |

## Citation keys

The keys below are cited in the test files and their support headers. Each
entry gives the reference and the files that cite it; the files name the
section or equation they use.

- `bamberger1987SecondOrderCorner`: A. Bamberger, P. Joly and J. E. Roberts
  (1987), *Second Order Absorbing Boundary Conditions for the Wave Equation: A
  Solution for the Corner Problem*, <https://inria.hal.science/inria-00075909>.
  Cited in `src/MaxwellSolvers/BoundaryOracles.h`, `core/solver/mur/ReflectionOracles.h`,
  `core/solver/mur/OpenRunSupport.h`, `core/solver/mur/test_mur_families.cpp`.
- `chew2014generalizedgauge`: W. C. Chew (2014), *Vector Potential
  Electromagnetic Theory with Generalized Gauge for Inhomogeneous Anisotropic
  Media*, [arXiv:1406.4780](https://arxiv.org/abs/1406.4780). Cited in
  `core/material/OwnerOracles.h`, `apps/planar-interface/InterfaceOracles.h`,
  `opt-in/diagnostics/test_interface_energy.cpp`, `test_spectral_flux.cpp`,
  `core/solver/formulation/test_o1vs_regression.cpp`, `test_plate_stack.cpp`,
  `test_smoothing_residuals.cpp` and ten files of `core/solver`.
- `christlieb2024GaugeConserving`: A. J. Christlieb, W. A. Sands and S. R.
  White (2025), *A Particle-in-Cell Method for Plasmas with a Generalized
  Momentum Formulation, Part III: A Family of Gauge Conserving Methods*,
  Journal of Scientific Computing 104(2), 38,
  [doi:10.1007/s10915-025-02953-7](https://doi.org/10.1007/s10915-025-02953-7);
  cited version [arXiv:2410.18414v1](https://arxiv.org/abs/2410.18414). Cited in
  `opt-in/diagnostics/test_monitors.cpp`, `test_monitor_records.cpp` and eight
  files of `core/solver`.
- `clemens2001FiniteIntegration`: M. Clemens and T. Weiland (2001), *Discrete
  Electromagnetism with the Finite Integration Technique*, Progress In
  Electromagnetics Research 32, 65–87,
  [doi:10.2528/PIER00080103](https://doi.org/10.2528/PIER00080103). Cited in
  `core/solver/operators/test_staggered.cpp`, `core/solver/support/MonitorTestSupport.h`,
  `opt-in/diagnostics/test_monitors.cpp`.
- `ellingson2020ElectromagneticsVol2`: S. W. Ellingson (2020),
  *Electromagnetics, Vol. 2*, Virginia Tech Publishing,
  [doi:10.21061/electromagnetics-vol-2](https://doi.org/10.21061/electromagnetics-vol-2).
  Cited in `apps/planar-interface/InterfaceOracles.h`.
- `engquist1977AbsorbingBoundaryWaves`: B. Engquist and A. Majda (1977),
  *Absorbing Boundary Conditions for the Numerical Simulation of Waves*,
  Mathematics of Computation 31(139), 629–651,
  [doi:10.1090/S0025-5718-1977-0436612-4](https://doi.org/10.1090/S0025-5718-1977-0436612-4).
  Cited in `src/MaxwellSolvers/BoundaryOracles.h`, `core/solver/mur/ReflectionOracles.h`.
- `eymard2000FiniteVolume`: R. Eymard, T. Gallouët and R. Herbin (2000),
  *Finite Volume Methods*, in Handbook of Numerical Analysis, vol. 7, Elsevier,
  713–1020, doi:10.1016/S1570-8659(00)07005-8. Cited in
  `core/material/OwnerOracles.h`, `apps/planar-interface/InterfaceOracles.h`.
- `fallahi2020mithra20fullwavesimulation`: A. Fallahi (2020), *MITHRA 2.0: A
  Full-Wave Simulation Tool for Free Electron Lasers*,
  [arXiv:2009.13645](https://arxiv.org/abs/2009.13645). Cited in
  `src/MaxwellSolvers/OuterLayerOracles.h`, `apps/planar-interface/InterfaceOracles.h`,
  `core/input/check_runs.py`,
  `opt-in/diagnostics/test_probe_full.cpp`, `test_spectral_flux.cpp`, seven files of `apps/vacuum-wave` and
  twenty-one files of `core/solver`.
- `fitzpatrick2014ClassicalElectromagnetism`: R. Fitzpatrick (2014), *Classical
  Electromagnetism*, <https://farside.ph.utexas.edu/teaching/jk1/jk1.html>.
  Cited in `core/input/check_runs.py`, `core/input/test_input.cpp`,
  `core/solver/accuracy/test_comoving.cpp`, `core/solver/accuracy/ComovingPotentials.h`.
- `fornberg1988FiniteDifferenceFormulas`: B. Fornberg (1988), *Generation of
  Finite Difference Formulas on Arbitrarily Spaced Grids*,
  [doi:10.1090/S0025-5718-1988-0935077-0](https://doi.org/10.1090/S0025-5718-1988-0935077-0).
  Cited in `src/MaxwellSolvers/OuterLayerOracles.h`, `core/solver/mur/test_mur_outer_layer.cpp`.
- `gedney2011IntroductionFdtd`: S. D. Gedney (2011), *Introduction to the
  Finite-Difference Time-Domain (FDTD) Method for Electromagnetics*,
  [doi:10.1007/978-3-031-01712-4](https://doi.org/10.1007/978-3-031-01712-4).
  Cited in `core/solver/accuracy/MediumOracles.h`.
- `gustafsson1972StabilityTheoryII`: B. Gustafsson, H.-O. Kreiss and A.
  Sundström (1972), *Stability Theory of Difference Approximations for Mixed
  Initial Boundary Value Problems. II*, Mathematics of Computation 26(119),
  649–686, [doi:10.1090/S0025-5718-1972-0341888-3](https://doi.org/10.1090/S0025-5718-1972-0341888-3).
  Cited in `apps/planar-interface/InterfaceOracles.h`.
- `heinzel2002SpectrumSpectralDensity`: G. Heinzel, A. Rüdiger and R.
  Schilling (2002), *Spectrum and spectral density estimation by the Discrete
  Fourier transform (DFT), including a comprehensive list of window functions
  and some new flat-top windows*, Max-Planck-Institut für Gravitationsphysik,
  [hdl:11858/00-001M-0000-0013-557A-5](https://hdl.handle.net/11858/00-001M-0000-0013-557A-5).
  Cited in `opt-in/diagnostics/test_probe.cpp`, `test_probe_full.cpp`,
  `core/solver/accuracy/test_comoving.cpp`, `test_convergence.cpp`, `test_gauge_growth.cpp`.
- `higdon1986AbsorbingDifferenceMultidim`: R. L. Higdon (1986), *Absorbing
  Boundary Conditions for Difference Approximations to the Multi-Dimensional
  Wave Equation*, Mathematics of Computation 47, 437–459,
  [doi:10.1090/S0025-5718-1986-0856696-4](https://doi.org/10.1090/S0025-5718-1986-0856696-4).
  Cited in `core/solver/mur/ReflectionOracles.h`.
- `jeannerod2013ImprovedErrorBounds`: C.-P. Jeannerod and S. M. Rump (2013),
  *Improved Error Bounds for Inner Products in Floating-Point Arithmetic*,
  [doi:10.1137/120894488](https://doi.org/10.1137/120894488). Cited in
  `core/solver/support/OwnedStatistics.h`.
- `jones1988MultiPointImpedance`: M. G. Jones and T. L. Parrott (1988),
  *Evaluation of a Multi-Point Method for Determining Acoustic Impedance*, NASA
  TM-100637, [NTRS 19880017529](https://ntrs.nasa.gov/citations/19880017529).
  Cited in `core/solver/mur/test_open_beam.cpp`, `core/solver/mur/ReflectionRun.h`,
  `core/solver/mur/TwoWaveState.h`.
- `kreiss2002SecondOrderWave`: H.-O. Kreiss, N. A. Petersson and J. Yström
  (2002), *Difference Approximations for the Second Order Wave Equation*, SIAM
  J. Numer. Anal. 40, 1940–1967,
  [doi:10.1137/S0036142901397435](https://doi.org/10.1137/S0036142901397435).
  Cited in `core/solver/accuracy/MediumOracles.h`, `core/solver/support/RandomFields.h`,
  `core/solver/mur/test_mur_stability.cpp`,
  `core/solver/formulation/test_smoothing_residuals.cpp`,
  `opt-in/diagnostics/test_interface_energy.cpp`.
- `mohr2025Codata2022`: P. J. Mohr, D. B. Newell, B. N. Taylor and E. Tiesinga
  (2025), *CODATA Recommended Values of the Fundamental Physical Constants:
  2022*, Reviews of Modern Physics 97(2), 025002,
  [doi:10.1103/RevModPhys.97.025002](https://doi.org/10.1103/RevModPhys.97.025002).
  Cited in `core/input/check_runs.py`, `core/input/test_input.cpp`.
- `mur1981AbsorbingBoundaryFdtd`: G. Mur (1981), *Absorbing Boundary
  Conditions for the Finite-Difference Approximation of the Time-Domain
  Electromagnetic-Field Equations*,
  [doi:10.1109/TEMC.1981.303970](https://doi.org/10.1109/TEMC.1981.303970).
  Cited in `src/MaxwellSolvers/BoundaryOracles.h`, `src/MaxwellSolvers/HaloOrder.cpp`,
  `core/material/OwnerOracles.h`, `core/solver/mur/ReflectionOracles.h`,
  `core/solver/mur/OpenRunSupport.h`, `core/solver/mur/test_mur_faces.cpp`,
  `core/solver/mur/test_mur_refinement.cpp`.
- `ogita2005AccurateSumDot`: T. Ogita, S. M. Rump and S. Oishi (2005), *Accurate Sum
  and Dot Product*, SIAM Journal on Scientific Computing 26(6), 1955–1988,
  [doi:10.1137/030601818](https://doi.org/10.1137/030601818). Cited in
  `opt-in/diagnostics/test_compensated_sums.cpp`.
- `orfanidis2016ElectromagneticWavesAntennas`: S. J. Orfanidis (2016),
  *Electromagnetic Waves and Antennas*, Rutgers University,
  <https://ece.rutgers.edu/orfanidis>. Cited in
  `core/solver/formulation/test_plate_stack.cpp`.
- `oskooi2010meep`: A. F. Oskooi, D. Roundy, M. Ibanescu, P. Bermel, J. D.
  Joannopoulos and S. G. Johnson (2010), *Meep: A flexible free-software package
  for electromagnetic simulations by the FDTD method*, Computer Physics
  Communications 181, 687–702,
  [doi:10.1016/j.cpc.2009.11.008](https://doi.org/10.1016/j.cpc.2009.11.008).
  Cited in `core/solver/mur/test_open_beam.cpp`, `opt-in/diagnostics/test_probe_full.cpp`,
  `test_spectral_flux.cpp`, `src/MaxwellSolvers/HaloOrder.cpp`.
- `ryu2016potentialfdtd`: C. J. Ryu, A. Y. Liu, W. E. I. Sha and W. C. Chew
  (2016), *Finite-Difference Time-Domain Simulation of the Maxwell–Schrödinger
  System*, IEEE Journal on Multiscale and Multiphysics Computational Techniques
  1, 40–47, [doi:10.1109/JMMCT.2016.2605378](https://doi.org/10.1109/JMMCT.2016.2605378).
  Cited in `src/MaxwellSolvers/OuterLayerOracles.h`, `core/material/OwnerOracles.h`,
  `apps/planar-interface/InterfaceOracles.h`, `opt-in/diagnostics/test_probe_full.cpp`,
  `test_spectral_flux.cpp` and six files of `core/solver`.
- `sakkaplangkul2021YeeDispersiveMedia`: P. Sakkaplangkul and V. A. Bokil
  (2021), *Convergence Analysis of Yee-FDTD Schemes for 3D Maxwell's Equations
  in Linear Dispersive Media*, International Journal of Numerical Analysis and
  Modeling 18(4), 524–568,
  [doi:10.4208/ijnam.v18.n4.p524](https://doi.org/10.4208/ijnam.v18.n4.p524).
  Cited in `apps/planar-interface/test_plane_interface.cpp`,
  `apps/interface-movies/test_movie_start.cpp`.
- `salari2000CodeVerificationMms`: K. Salari and P. Knupp (2000), *Code
  Verification by the Method of Manufactured Solutions*, Sandia National
  Laboratories, SAND2000-1444, [doi:10.2172/759450](https://doi.org/10.2172/759450).
  Cited in `core/solver/accuracy/test_manufactured.cpp`, `core/solver/accuracy/Convergence.h`.
- `trefethen1982GroupVelocity`: L. N. Trefethen (1982), *Group Velocity in
  Finite Difference Schemes*, SIAM Review 24(2), 113–136,
  [doi:10.1137/1024038](https://doi.org/10.1137/1024038). Cited in
  `core/solver/mur/ReflectionOracles.h`, `apps/planar-interface/InterfaceOracles.h`.
- `trefethen1996FiniteDifferenceSpectral`: L. N. Trefethen (1996), *Finite
  Difference and Spectral Methods for Ordinary and Partial Differential
  Equations*, unpublished text,
  <https://people.maths.ox.ac.uk/trefethen/pdetext.html>. Cited in
  `core/solver/operators/test_operators.cpp`, `core/solver/mur/test_mur_reflection.cpp`.
- `yee1966MaxwellIsotropicMedia`: K. S. Yee (1966), *Numerical Solution of
  Initial Boundary Value Problems Involving Maxwell's Equations in Isotropic
  Media*, IEEE Transactions on Antennas and Propagation 14(3), 302–307,
  [doi:10.1109/TAP.1966.1138693](https://doi.org/10.1109/TAP.1966.1138693).
  Cited in `apps/planar-interface/InterfaceOracles.h`.
