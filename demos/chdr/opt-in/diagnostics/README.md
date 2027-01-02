# ChDR opt-in diagnostics

Seven of the ten headers in this directory measure a running `ChdrSolver<Base>`
(`core/solver/ChdrSolver.h`). They change neither its update nor its potential histories. Two,
`CoupledProduct.h` and `CoupledResiduals.h`, hold the parts of these measurements for a coupled
permittivity matrix and take fields and coefficients without a solver. The tenth,
`CompensatedSums.h`, is a summation helper and measures nothing. All names are in namespace
`chdr::diagnostics`.

- `Monitors.h` evaluates residuals of the discrete identities of the vacuum potential update.
- `MonitorExpressions.h` supplies the residual arithmetic, its normalization and the reductions.
- `MonitorRecords.h` evaluates the Gauss-law defect and compares it with its discrete formula.
- `FourierProbe.h` accumulates running time transforms of selected field components.
- `SpectralFlux.h` forms the spectral energy flux through a rectangle of cell faces from a gathered
  probe record.
- `FieldEnergy.h` sums the two discrete potential invariants of the O1-VS formulation.
- `AlignedFieldEnergy.h` sums the electromagnetic energy of the time-aligned staggered R2 fields.
- `CoupledProduct.h` forms the products of a coupled permittivity matrix
  (`core/material/CoupledAction.h`) with the vector part of a potential level, with valid values
  in the ghosts beyond an open boundary, and with the electric field.
- `CoupledResiduals.h` holds the gauge residual and the residual of Gauss's law for such a
  matrix.
- `CompensatedSums.h` holds the compensated sums that `FieldEnergy.h` and `SpectralFlux.h` use.

The diagnostics are opt-in. No file under `core/` includes them, and `ChdrSolver::solve()`
allocates and evaluates none of them. A program that uses them links the CMake target
`chdr-diagnostics`, an INTERFACE library that links `chdr-core`, and includes each header by its
path from `demos/chdr`, for example `#include "opt-in/diagnostics/Monitors.h"`. Units and labels
follow `core/solver/README.md`, section "Units and labels": \f$c=\epsilon_0=\mu_0=1\f$, and after
\f$k\f$ completed solves `A_n` holds potential slot \f$k\f$ and `A_nm1` slot \f$k-1\f$. The monitors
and the probe take their time pairing, sample times and component positions from the solver's
`LevelContract` (`core/base/LevelContract.h`). `FourierProbe`, the static functions
`Monitors::gauge` and `Monitors::continuity`, and `gaussDefect` of `MonitorRecords.h` also accept
fields without a solver. Every call that
reduces data is collective: all ranks of the field layout make it in the same order. Kernels run
on the field execution space; only field halos, reduction scalars and the gathered probe output
cross MPI. Outside the tests, `apps/planar-interface/PlanePulse.h` uses the probe and
`potentialEnergy`, `opt-in/output/FieldRunOutput.h` uses both energies, and the E24 program
(`experiments/E24_rigid_bunch_in_vacuum`) uses `Monitors::gauge`, `Monitors::continuity` and
`gaussDefect`. The residual evaluator of the E25 and E28 programs
(`experiments/E25_rigid_bunch_beside_planar_dielectric/E25Residuals.h`) uses `reduceResidual` and,
for a law with factors, `potentialProduct`, `electricProduct` and the two formulas of
`CoupledResiduals.h`. The E25 program also uses the probe and `spectralFlux`. Only tests use the
`Monitors` object.

## Residual monitors (`Monitors.h`, `MonitorExpressions.h`)

`Monitors` brackets one `solve()` and reports how closely the evolved data satisfy the discrete
identities of the vacuum potential update. It checks the discretization and the field
reconstruction; it is not a physical observable.

```cpp
using namespace chdr::diagnostics;
Monitors monitors(solver.A_n);                           // all-periodic layout only
monitors.seedPreviousSource(previous);                   // optional: source of the preceding solve
const MonitorReport& report = monitors.advance(solver);  // beforeSolve, solve(), afterSolve
```

Let \f$k\f$ be the completed-solve count after the bracketed solve, \f$\phi[k]\f$ and
\f$\mathbf A[k]\f$ the scalar and vector parts of `A_n`, and \f$\phi[k-1]\f$, \f$\mathbf A[k-1]\f$
those of `A_nm1`. \f$D_h\f$ is the centred difference \f$D_c\f$ in the collocated reading, or the
compact forward/backward pair in the staggered reading [ryu2016potentialfdtd, Appendix A,
Eqs. (19)-(20)]. \f$C_h\f$ is the curl built from the same differences (forward differences in the
staggered reading), with the Cartesian component order of [schneider2010UnderstandingFdtd,
section 2.5, Eq. (2.24), p. 16]. `MonitorReport` holds one `ResidualMetrics` per residual:

- `divMagnetic_m` is \f$D_h\cdot\mathbf B\f$ of the output magnetic field; `divRawMagnetic_m` is
  \f$D_h\cdot(C_h\mathbf A[k])\f$. The staggered reading uses forward edge-to-vertex differences.
- `faraday_m[d]` is \f$[(C_h\mathbf A[k])_d-(C_h\mathbf A[k-1])_d]/\Delta t+(C_h\mathbf E)_d\f$
  with the output E. The vector-potential difference cancels the raw-curl difference, and the
  scalar gradient has zero discrete curl because coordinate differences commute (deduction from
  [fallahi2020mithra20fullwavesimulation, Eqs. (3.8)-(3.9)]).
- `gauge_m` is
  \f[G_w=\frac{\phi[k]-\phi[k-1]}{\Delta t}+D_h\cdot\bigl(w\mathbf A[k]+(1-w)\mathbf A[k-1]\bigr),\f]
  with \f$w\f$ from `LevelContract::gaugeWeight()`: 1 for R2, 1/2 for R1, 0 for R2Prime. The
  vector term then has the time of the scalar difference, \f$t_k\f$, \f$t_{k-1/2}\f$ or
  \f$t_{k-1}\f$ with \f$t_k=k\Delta t\f$ (deduction from [christlieb2024GaugeConserving, Eq. (29)]
  and the time table of `LevelContract`). The staggered divergence is the backward face-to-centre
  difference [ryu2016potentialfdtd, Appendix A, Eq. (23)].
- `continuity_m` is \f$(\rho_n-\rho_{n-1})/\Delta t+D_h\cdot(w\mathbf J_n+(1-w)\mathbf J_{n-1})\f$,
  where \f$n\f$ and \f$n-1\f$ denote the sources consumed by the bracketed and by the preceding
  solve. It is the source counterpart of \f$G_w\f$, with the same time pairing (deduction from
  [christlieb2024GaugeConserving, Lemma 3.3]). `beforeSolve` evaluates it;
  `continuityAvailable_m` states whether the preceding source is known.
- `gaussDefect_m` and `gauss_m` are described in the next section.

For a residual of an output field (B or E), the scale in the normalization below is the absolute
evaluation of that field's reconstruction formula from the potentials, not the stored field.

| Residual | Collocated reading | Staggered reading (R2, Standard) |
|---|---|---|
| `divMagnetic_m`, `divRawMagnetic_m` | Zero to round-off | Zero to round-off |
| `faraday_m`, raw magnetic fields of adjacent slots | Zero to round-off | Zero to round-off |
| `gauge_m` and `continuity_m` | The gauge residual follows the discrete wave equation, driven by the continuity residual | Same relation with staggered differences |
| `gaussDefect_m` for R2 | Laplacian/composed-gradient difference minus the time difference of the auxiliary gauge | Minus the time difference of the auxiliary gauge |
| `gauss_m` | Zero to round-off | Zero to round-off |

The exact curl/divergence cancellations are deductions from commuting periodic differences
[clemens2001FiniteIntegration, section 2, Eqs. (18)-(24)]. The relation between the gauge and
continuity residuals is the discrete form of [christlieb2024GaugeConserving, Lemma 3.3,
Eq. (38)]; both residuals are reported, not required to vanish. The monitors do not detect every
error. Centred first differences annihilate checkerboard modes, so vanishing derivative-based
residuals do not exclude grid-scale potentials [trefethen1996FiniteDifferenceSpectral,
section 5.3, p. 203], and there is no Ampère residual. A common shift of the charge and current
time labels preserves the continuity identity, so the monitors cannot validate source time labels
(`LevelContract::halfStepLabel`); analytic source comparisons must fix them.

**Normalization.** Each residual is a `monitorDetail::Expression` that carries its value \f$R\f$
and its absolute evaluation \f$S\f$: the same expression with coefficient magnitudes and with every
subtraction replaced by the addition of input magnitudes. Nested stencils propagate this scale;
`monitorDetail::Workspace` exchanges the halos of both parts before the outer stencil. A residual
that cancels to round-off is thus compared with the size of the cancelling terms, not with its
own nearly zero value. `ResidualMetrics` reports \f$\max(\lvert R\rvert/S)\f$
(`cell_m`), \f$\max\lvert R\rvert/\max S\f$ (`global_m`), \f$\max\lvert R\rvert\f$ (`maxAbs_m`),
\f$\max S\f$ (`maxScale_m`), and the Euclidean norms of \f$R\f$ (`l2_m`) and \f$S\f$ (`scaleL2_m`)
without a cell-volume factor. Zero divided by zero is zero; a nonzero residual with zero scale, or
a nonfinite residual, gives an infinite ratio. The scale is a deduction from the absolute error
scale of [jeannerod2013ImprovedErrorBounds, section 1, Eq. (1.6)]. It is a cancellation-free
diagnostic scale, not an error bound: Theorem 4.2 there covers inner products with separately
rounded operations, not nested expressions that the compiler contracts to fused multiply-add.
Only owned cells enter the reductions; maxima use `MPI_MAX` and squared norms `MPI_SUM`, on plain
doubles. A maximum is exact in any reduction order, so the four maxima do not depend on the
decomposition; the last bits of `l2_m` and `scaleL2_m` can (deduction).

**Contract.**

- The constructor takes a four-component field on the solver's mesh and layout. It throws
  `std::invalid_argument` for a layout that is not periodic on every axis, before it allocates
  work arrays. The identities rest on periodic index shifts, which commute. Next to a Mur face
  the stencils would read the outermost Mur layer and the exterior ghosts, which hold a one-sided
  extrapolation (`core/solver/README.md`, section "Periodic and Mur boundaries"). A correct
  boundary residual needs more than that closure: a scale rule for the closed values, the
  boundary terms of the closed operators and a separate boundary reduction. The record test
  `OpenGaugeRecords` (`chdr.solver.open.record.gauge`) evaluates gauge and Gauss residuals near
  Mur faces with its own normalization.
- `beforeSolve` throws `std::logic_error` for a material solver whose `homogeneousPermittivity()`
  or `formulationParameters().alpha_m` differs from one; a nonuniform map reports a NaN
  permittivity and is refused too. The identities are those of the vacuum update. In a
  homogeneous medium the gauge condition and Gauss's law are
  \f$\nabla\cdot\mathbf A+\varepsilon\partial_t\phi=0\f$ and
  \f$\nabla\cdot(\varepsilon\mathbf E)=\rho\f$ [chew2014generalizedgauge, section 2, Eqs. (4),
  (11)], so the vacuum residuals of an exact medium solution do not vanish. At
  \f$\varepsilon=1\f$ the generalized gauge
  \f$\nabla\cdot(\varepsilon\mathbf A)=-\chi\partial_t\phi\f$ with \f$\chi=\alpha\varepsilon^2\f$
  [chew2014generalizedgauge, Eqs. (15), (18)], which is the gauge coefficient of every solver at
  \f$\varepsilon=1\f$, becomes
  \f$\nabla\cdot\mathbf A+\alpha\partial_t\phi=0\f$, and the O1-VS update adds
  \f$-(1-1/\alpha)D_d^+(D^-\cdot\mathbf A)\f$ to the effective source of vector component \f$d\f$
  (deduction from `O1VSOperator::curlCorrection` and `core/solver/formulation/O1VSUpdate.h`). With
  \f$\varepsilon=1\f$ and \f$\alpha=1\f$ these forms reduce to the vacuum forms, so such a
  material solver is accepted; `O1VS.VacuumBits` shows that
  the O1-VS update then reproduces the vacuum potentials and fields bit for bit. The refusal
  occurs before any input is captured; it rejects the diagnostic, not the solver. Medium tests
  evaluate their own gauge and Gauss residuals (`tests/core/solver/accuracy/WaveNorms.h`).
- Write the source and make the potential halos valid before `beforeSolve`. It copies `A_nm1`,
  the output E and the source; at count zero it first calls `reconstructEB()`. `afterSolve`
  evaluates the step and keeps its source for the next continuity residual; `advance` calls
  `beforeSolve`, `solve()` and `afterSolve`. `evaluate` re-evaluates the retained step from
  `consumedSource()`, so a later write to the live source does not change the result.
- `afterSolve` and `evaluate` throw `std::logic_error` unless the solver is the same object, with
  the same history revision and time step, exactly one solve later. A second `beforeSolve`
  without `afterSolve` also throws. Monitoring can start at any count and can skip solves.
  Continuity needs the source of the immediately preceding solve of the same solver, history
  revision and time step; otherwise `continuityAvailable_m` is false, which is not a measured
  zero. `seedPreviousSource(source)` declares that source for the next step only.
- All readings that `ChdrSolver` accepts are supported: R1, R2 and R2Prime with the Standard or
  NonStandard stencil in the collocated reading, and R2 with Standard in the staggered reading.
  The formulas assume the inherited vacuum step and sources written before `solve()`.

**Cost and output.** A `Monitors` object allocates 23 doubles per cell, halos included: five
four-component fields (the `A_nm1` copy, two source copies, the value and scale arrays of the
workspace) and one three-component copy of E. A monitored step with continuity available makes
four full-field device copies, 14 halo fills and nine residual reductions with two
`MPI_Allreduce` calls each; without continuity it makes two halo fills and one reduction fewer.
No full-field host mirror is made. `afterSolve`, `advance` and `evaluate` return the
`MonitorReport`, identical on every rank; `report()` returns the last one. `Monitors` writes no
file.

## Gauss formula check (`MonitorRecords.h`)

`evaluateGauss(solver, oldestA, consumedSource, previousElectric, workspace)` returns a
`GaussReport`. `Monitors::afterSolve` stores its `defect_m` as `gaussDefect_m` and its
`identity_m` as `gauss_m`. `gaussDefect(electric, source, spatialDiscretization)` evaluates the
defect alone for a given electric field and charge density, without a work array or a potential
history; the caller chooses the charge density that belongs to the time of the field.

- `defect_m` is the physical defect \f$D_h\cdot\mathbf E-\rho\f$, with \f$\rho\f$ from the retained
  source of the completed solve. R2 and R1 use the new output E. R2Prime uses the E from before
  the solve, because its forward scalar difference needs the newly evolved scalar slot; its Gauss
  report is therefore one solve late.
- `identity_m` is the defect minus its discrete prediction. For collocated R2 after solve
  \f$k\f$, substitution of the scalar wave update gives
  \f[D_c\cdot\mathbf E[k]-\rho_s[k-1]=L_h\phi[k-1]-D_c\cdot D_c\phi[k-1]
     -\frac{\Gamma_0[k]-\Gamma_0[k-1]}{\Delta t},\f]
  where \f$\rho_s[j]\f$ is the charge of the source that advances slot \f$j\f$ to \f$j+1\f$,
  \f$\Gamma_0[k]=(\phi[k]-\phi[k-1])/\Delta t+D_c\cdot\mathbf A[k]\f$ is the auxiliary backward
  gauge, and \f$L_h\f$ is the wave Laplacian of the solver's stencil (deduction from
  [christlieb2024GaugeConserving, Theorem 3.5] and [fallahi2020mithra20fullwavesimulation,
  Eqs. (3.6)-(3.9)]). R1 takes its scalar gradient from the current slot, so its double gradient
  is \f$D_c\cdot D_c\phi[k]\f$ while the wave-operator term keeps \f$\phi[k-1]\f$; R1 uses
  \f$\Gamma_0\f$, not its reported mean gauge \f$G_{1/2}\f$. R2Prime pairs each scalar difference
  with the preceding vector slot. In the staggered reading the backward divergence of the forward
  gradient equals the Standard Laplacian, so the prediction is
  \f$-(\Gamma_0[k]-\Gamma_0[k-1])/\Delta t\f$ alone, with the backward divergence in
  \f$\Gamma_0\f$ (deduction by substitution from [ryu2016potentialfdtd, Appendix A,
  Eqs. (19)-(23)]).

A small `identity_m` shows agreement with the formula; it does not imply a small `defect_m`. The
collocated defect contains the mismatch \f$L_h-D_c\cdot D_c\f$, whose symbol `core/solver/README.md`
gives; its leading smooth-mode term is of order \f$h^2\f$, and it does not vanish at grid scale.
In the staggered reading the defect equals \f$-(\Gamma_0[k]-\Gamma_0[k-1])/\Delta t\f$ up to
`identity_m`, and \f$\Gamma_0\f$ is the reported R2 gauge residual. The defect therefore stays zero
in a sourced staggered run when the histories start with zero discrete gauge residual and the
sources satisfy the matching discrete continuity equation (deduction from
[christlieb2024GaugeConserving, Theorem 3.3 and Theorem 3.5, Eq. (43)]). The check is part of the
`Monitors` cost: one E halo fill, one gradient fill with two halo exchanges and two reductions.

## Fourier probe (`FourierProbe.h`)

`FourierProbe` accumulates a running time transform at each cell of an inclusive global-index box
(`ProbeBox`: point, line, plane or slab) for selected channels and frequencies, without storing a
time history. `apps/planar-interface/PlanePulse.h` computes reflection and transmission
coefficients from two point probes.

```cpp
const ProbeBox point{{ix, iy, iz}, {ix, iy, iz}};
SolverFourierProbe probe(solver, point, {{Quantity::Electric, 2}}, {nu}, 0, N);
probe.sample();                             // count 0: reconstructs the initial E and B first
for (std::int64_t n = 1; n < N; ++n) {
    solver.solve();
    probe.sample();                         // completed-solve count n
}
const ProbeRecord record = probe.gather();  // collective; values on rank 0 only
```

**Transform.** `LevelContract` gives channel \f$c\f$ the half-step label \f$m_c\f$: the sample
\f$f_c[k]\f$ represents the time \f$(k+m_c/2)\Delta t\f$. With \f$\nu\f$ in cycles per step and
\f$\omega=2\pi\nu/\Delta t\f$, the probe computes
\f[\widehat f_c=\Delta t\sum_{n=0}^{N-1}w_n\,f_c[k_0+n]\,e^{2\pi i\nu(k_0+n+m_c/2)}\f]
over the half-open gate \f$k_0\le k<k_0+N\f$ [oskooi2010meep, section 5.1, Eq. (6);
oskooi2013sources, section 4.3, Eq. (4.6), with its normalization converted to forward factor
one]. There is no division by the sample count or the window sum and no area or volume factor.
`ProbeRecord::CONVENTION` records the full convention: time kernel \f$e^{+i\omega t}\f$, spatial
kernel \f$e^{-i\mathbf k\cdot\mathbf x}\f$, forward factor one, inverse factor \f$1/(2\pi)\f$ per
variable. The probe transforms time only.

The positive time exponential is the convention of both cited sources. For a real field the
transform with the opposite sign is the complex conjugate, so spectra of the two conventions must
not be combined without conjugation. The inverse transforms have the kernels \f$e^{-i\omega t}\f$
and \f$e^{i\mathbf k\cdot\mathbf x}\f$; a real plane wave therefore enters the spectrum at
\f$\omega>0\f$ through its component \f$e^{i(\mathbf k\cdot\mathbf x-\omega t)}\f$ (deduction). The
factor \f$\Delta t\f$ is the rectangle rule: \f$\widehat f_c\f$ is the discrete-time Fourier
transform of the gated samples. For a sampled harmonic signal the sum is a finite geometric
series with a closed form, which `test_probe_full.cpp` uses as its independent reference. The
trapezoid rule would differ only by half weights on the first and last samples, which are
negligible when the gate contains the whole pulse (deduction).

**Windows.** `ProbeWindow::Rectangle` has \f$w_n=1\f$. Use it for a pulse that the gate contains
completely: any other window weights the pulse samples unequally and changes the transform of the
pulse (deduction). `ProbeWindow::Hann` tapers both gate ends and so reduces the spectral leakage
of a signal that does not decay inside the gate [heinzel2002SpectrumSpectralDensity, section 8].
It is the periodic Hann window on gate-local indices, \f$w_n=[1-\cos(2\pi n/N)]/2\f$
[heinzel2002SpectrumSpectralDensity, section 8.1, Eq. (17)]. Its cosine completes one period over
the gate, so it has the cosine-sum form of [heinzel2002SpectrumSpectralDensity, Appendix B,
Eq. (48)]: for a harmonic signal the Hann sum is \f$\tfrac12D(\mu)-\tfrac14[D(\mu+1/N)+D(\mu-1/N)]\f$,
with \f$D\f$ the rectangle sum at frequency offset \f$\mu\f$, and the window sums have the closed
forms below (deduction). The record stores \f$S_1=\sum_nw_n\f$ and \f$S_2=\sum_nw_n^2\f$
[heinzel2002SpectrumSpectralDensity, Eqs. (19), (20)]. For Hann, \f$S_1=N/2\f$ when \f$N\ge2\f$
and \f$S_2=3N/8\f$ when \f$N\ge3\f$; \f$N=1\f$ gives \f$S_1=S_2=0\f$, and \f$N=2\f$ gives
\f$S_2=1\f$.

**Phase.** The host computes each phase from the integer half-step index \f$j=2k+m_c\f$: the
rounded product \f$p=(\nu/2)j\f$, its remainder \f$r=\mathrm{fma}(\nu/2,j,-p)\f$, and the argument
\f$2\pi[(p-\mathrm{nint}(p))+r]\f$, where \f$\mathrm{nint}\f$ is the nearest integer. The phase is
periodic in cycles [oskooi2010meep, Eq. (6)]; the construction is a deduction under the
round-to-nearest model [jeannerod2013ImprovedErrorBounds, section 1, Eq. (1.1)]. Each sample is
phased from its integer index, never from an accumulated time or a phase recurrence, so the
argument error does not grow with the step count (deduction). The gate end \f$k_0+N\f$ is at most
\f$2^{51}-2\f$, so the half-step index is exact in binary64.

**Channels.** A `ProbeChannel` names a `Quantity` and a Cartesian component: `Electric`,
`Magnetic` (output B), `RawMagnetic`, `Phi` (component zero), `VectorPotential` or `Current`. The
probe does not interpolate: it reads each channel at its own staggered position and records
per-channel coordinates \f$x_d=x_{0,d}+(i_d+1/2+o_d)h_d\f$, with \f$o_d\f$ from
`LevelContract::positionOffset` [ryu2016potentialfdtd, Appendix A, Eqs. (19)-(24)]. R1 electric
output has no single time label for a time-dependent scalar potential, so an R1 electric channel
requires the explicit `phiIsZero`.

A `Current` channel reads the source field. After \f$k\f$ solves the program writes the source
index \f$k\f$ for the next solve, but only after the observation. At the observation the source
field therefore still holds the index `LevelContract::sourceIndexAtObservation(k)` \f$=k-1\f$, the
source of the last solve. The contract label of the current is relative to the source index, and
`LevelContract::observationLabel` adds twice the difference of the two indices. With the current
label zero of `LevelContract`, the sample after \f$k\f$ solves is \f$J^{k-1}\f$ at \f$t_{k-1}\f$,
with \f$m_c=-2\f$ and the phase \f$e^{2\pi i\nu(k-1)}\f$. The probe does not average two source
indices.

**Contract.**

- The constructor throws `std::invalid_argument` for an invalid gate (nonfinite or nonpositive
  \f$\Delta t\f$, negative first step, no samples, gate end beyond \f$2^{51}-2\f$), an unknown
  window, no frequencies, a frequency outside \f$(0,1/2)\f$ or with nonfinite \f$\omega\f$, no
  channels, a `Charge` channel, a `Current` channel with a gate that contains step zero (no
  source is written there), an invalid component, an R1 electric channel without
  `phiIsZero`, a box outside the global domain or with a last index below its first, nonfinite
  geometry or nonpositive spacing, or an output larger than one MPI count. It also refuses E, B,
  raw-B and current channels in a box that touches the outermost layer of a nonperiodic axis:
  that layer supports the field reconstruction but is not an interior field sample, and its
  update reads no source. Potential channels remain valid there.
- `sample(step, electric, magnetic, rawMagnetic, currentA, source)` ignores steps outside the
  gate. Inside it, call it once per step, in order, on every rank; a duplicate or skipped step
  throws `std::logic_error`. `step` is the completed-solve count; at count zero, reconstruct the
  initial E and B first. `source` is the source field that the last solve read: call `sample`
  before the program writes the source of the next solve. All fields share the constructor
  field's layout and halo width.
- `gather()` is collective and requires the complete gate (`std::logic_error` otherwise). All ranks
  must construct the probe with the same box, channels and frequencies. Before the values move,
  rank zero checks that the owned cells of all ranks add up to the box size. After they arrive, it
  checks that every received record position lies inside the record and that every cell has
  exactly one owner. If a check fails, every rank throws `std::runtime_error`.

`SolverFourierProbe` binds a probe to one solver and takes \f$\Delta t\f$, the `LevelContract` and
the history revision from it. Construct it after the time step is selected and the histories are
loaded; it throws `std::invalid_argument` for a gate that starts before `completedSolves()`. Call
its parameterless `sample()` at every completed-solve count in the gate, including count zero
before the first solve, where it calls `evaluateInitialFields()`. For a raw-B channel it allocates one
three-component field and calls `computeRawMagneticField()` in each sample; the output B is not
changed. A current channel reads `sourceField()`, so call `sample()` after the solve and before
the source of the next solve is written, as `ChDRSimulationManager` does with `post_step()` and
`pre_step()`. After a history reload, `initialize()` or a time-step change, `sample()` throws
`std::logic_error`. The solver and its mesh and layout must outlive the binding.

**Cost and output.** For \f$P\f$ global box cells (\f$P_{\mathrm{local}}\f$ owned), \f$C\f$ channels
and \f$F\f$ frequencies, each rank stores \f$P\f$ global indices and \f$PC\f$ coordinates on the
host; the device holds \f$2P_{\mathrm{local}}CF\f$ accumulator doubles and a \f$2CF\f$ phase table.
Each sample waits for the preceding sample kernel, evaluates the phases on the host, copies them
to the device and launches one kernel over \f$P_{\mathrm{local}}C\f$ work items with \f$2F\f$
multiply-adds each, without MPI. `gather()` copies the owned accumulators to a host buffer of
\f$2P_{\mathrm{local}}CF\f$ doubles, together with the record position of each owned cell.
`MPI_Gather` collects the number of owned cells of each rank on rank zero, and two `MPI_Gatherv`
calls collect the positions and the values in rank order [mpi2023Standard41, section 6.5]. Rank
zero copies each received cell to its record position without arithmetic. The gathered value is
therefore the owner's temporal sum bit for bit at every rank count, signed zeros and NaN payloads
included. Rank zero holds a receive buffer of \f$2PCF\f$ doubles and \f$P\f$ ints and the record
of another \f$2PCF\f$ doubles. It releases its send buffer before it fills the record. No other
rank allocates a global value array. Two `MPI_Bcast` calls distribute the results of the
ownership checks. The constructor bound \f$2PCF\le2^{31}-1\f$ also bounds every count and
displacement of the `MPI_Gatherv` calls, which take `int` arguments. Real and imaginary parts
travel as `MPI_DOUBLE`, because IPPL's type table maps `Kokkos::complex<double>` to
`MPI_CXX_FLOAT_COMPLEX` (`src/Communicate/DataTypes.h`), a type of half the size. `gather()`
returns a `ProbeRecord` whose values are complete on communicator rank zero only; other ranks
receive the metadata with empty `values_m` and `ownership_m`.
`values_m` is ordered cell, channel, frequency, real/imaginary part, with cells in x, y, z order
and z contiguous; `value(cell, channel, frequency)` returns one complex value. The metadata holds
the gate, \f$\Delta t\f$, the window and its sums, the `LevelContract`, `phiIsZero_m`, origin,
spacing, the frequencies in cycles per step and the angular frequencies \f$2\pi\nu/\Delta t\f$,
the channel labels and offsets, global indices, coordinates and ownership counts. The probe
writes no file.

## Spectral flux (`SpectralFlux.h`)

`spectralFlux(record, surface)` computes the spectral energy flux through a rectangle of cell faces
from one gathered `ProbeRecord`. `subtract(a, b)` replaces the amplitudes of record `a` by the
difference of two matched records. Both functions run on the host with the record of
communicator rank zero. They make no MPI call and launch no kernel.

```cpp
const FluxSurface surface{2, 1, iS, {ia0, ib0}, {ia1, ib1}};  // normal z, flux along +z
SolverFourierProbe probe(solver, fluxProbeBox(surface, solver.levelContract()),
                         fluxProbeChannels(surface), frequencies, k0, N);
// sample() at every count of the gate, as for the probe above
const ProbeRecord record = probe.gather();  // collective
if (rank == 0)
    flux = spectralFlux(record, surface).terms_m[f].total();
```

**Surface.** `FluxSurface` holds the normal axis \f$d\f$, the orientation \f$s=\pm1\f$, the global
layer index \f$i_S\f$ and an inclusive rectangle \f$R\f$ of global index pairs \f$(i_a,i_b)\f$, with
\f$a=(d+1)\bmod3\f$ and \f$b=(d+2)\bmod3\f$, so that \f$\mathbf e_a\times\mathbf e_b=\mathbf e_d\f$.
The flux along \f$s\mathbf e_d\f$ counts as positive. The surface consists of the positive cell
faces normal to \f$d\f$ of the cells of layer \f$i_S\f$ over \f$R\f$. The flux needs the staggered
reading (see **Readings**). `fluxProbeBox(surface, contract)` returns the layers \f$i_S\f$ and
\f$i_S+1\f$ over \f$R\f$. The probe constructor checks this box against the global index range
\f$[g_0,g_1]\f$ of each axis with two rules. First, the box must lie inside the range, also on a
periodic axis, so \f$i_S\f$ cannot be the last layer of an axis. Second, on an axis that is not
periodic, a box with an E, B or raw-B channel must not start at \f$g_0\f$ and must not end at
\f$g_1\f$ (see the probe contract above). For the flux channels this requires \f$g_0<i_S\f$ and
\f$i_S+1<g_1\f$ on a non-periodic normal axis, and \f$R\f$ strictly inside \f$[g_0,g_1]\f$ on a
non-periodic tangential axis. `fluxProbeChannels(surface)` returns
\f$E_a\f$, \f$E_b\f$, \f$B_a\f$ and \f$B_b\f$. A record may hold more channels and cells, in any
order: `spectralFlux` finds its channels by quantity and component and its cells by global index.

**Definition.** For each frequency \f$\nu\f$ of the record, \f$\Phi_S=\Phi_S^{(1)}+\Phi_S^{(2)}\f$
with
\f[\Phi_S^{(1)}=2sh_ah_b\sum_{\mathbf i\in\mathcal S}\mathrm{Re}\bigl[\langle\hat E_a\rangle\hat B_b^*\bigr],
\qquad
\Phi_S^{(2)}=-2sh_ah_b\sum_{\mathbf i\in\mathcal S}\mathrm{Re}\bigl[\langle\hat E_b\rangle\hat B_a^*\bigr],\f]
where \f$\mathcal S\f$ is the set of surface cells and \f$\langle\cdot\rangle\f$ the mean of the
layers \f$i_S\f$ and \f$i_S+1\f$. The first term is sampled on the centers of the cell edges
parallel to \f$b\f$ in the plane of the surface, the second on those parallel to \f$a\f$
[ryu2016potentialfdtd, Appendix A, Eqs. (19)-(24)]. \f$\Phi_S\f$ is the discrete form of
\f[\frac{dW_S}{df}=2\int_S\mathrm{Re}\bigl(\tilde{\mathbf E}\times\tilde{\mathbf H}^*\bigr)\cdot\mathbf n\,dA\f]
at \f$f=\nu/\Delta t\f$, with \f$\mathbf n=s\mathbf e_d\f$ and \f$\mathbf H=\mathbf B\f$ in solver
units. The integrand is that of [oskooi2010meep, section 5.1, Eq. (5)], which conjugates
\f$\mathbf E\f$ instead and so has the same real part. The factor two is the Parseval identity of a
real signal, written for positive frequencies only (deduction). The products are formed from the
transformed amplitudes, because the transform of the instantaneous flux is not the flux of the
transforms [oskooi2010meep, section 5.1, footnote 3]. The unit is the solver energy times the
solver time. There is no division by the sample count, the window sum or the area.

**Pairing.** In the staggered reading the pairing is the energy flux of the leapfrog scheme
(deduction). The reconstructed fields obey \f$(B^n-B^{n-1})/\Delta t=-C_+E^{n-1/2}\f$ with the forward curl \f$C_+\f$. Without
charge, current and gauge residual they also obey
\f$\varepsilon(E^{n+1/2}-E^{n-1/2})/\Delta t=C_-B^n\f$ with the backward curl \f$C_-\f$. Insertion
of both laws into the change of the discrete field energy of a slab of cell layers leaves only the
products on the two bounding planes. The permittivity cancels before the sums are rearranged, so
the pairing also holds where the surface lies on a dielectric interface. The balance for
continuous time on a closed grid is [schuhmann2001DiscreteEnergyFIT, Eq. (30)]. The text after
that equation states that the radiation term of a sub-domain needs a discrete energy-flow vector,
for which components of the discrete electric and magnetic voltages are interpolated locally. The
two-point mean of \f$E\f$ along the normal is such a local interpolation (deduction). Under R2 the
half-step labels of `Electric` and `Magnetic` are both \f$-1\f$, because the magnetic output is the
mean of the raw fields of two adjacent potential slots [fallahi2020mithra20fullwavesimulation,
Eqs. (3.50)-(3.52)].

**Readings.** `spectralFlux` takes the time and the position of each factor from the record, that
is, from the half-step labels and position offsets that the probe resolved from the solver's
`LevelContract`. The four channels must have one half-step label, which refuses R1. Both pairs
\f$(E_a,B_b)\f$ and \f$(E_b,B_a)\f$ must have equal tangential offsets and a magnetic offset along
\f$d\f$ that is one half larger than the electric one. This is the staggered reading, and the
two-layer mean then places E at the magnetic sample. The mean is linear, so it acts on the
transformed amplitudes and not on the time samples (deduction). Every other combination is
refused, also the collocated reading. There no product of E and B samples near the plane is the
energy flux of the update (deduction): the centered difference \f$D_c\f$ couples a cell layer only
with its two neighbours, so a summation by parts across the plane gives products of E in one
layer with B in the next layer. In addition, Ampère's law with the centered curl does not hold,
because the Laplacian of the update differs from \f$D_c\cdot D_c\f$ (`core/solver/README.md`,
section "Operators"). The energy balance of a region could therefore not close.

**Refusals.** `spectralFlux` throws `std::invalid_argument` for an invalid surface, a record
without complete values (the record of a rank other than zero), a missing tangential channel,
half-step labels that differ, component positions other than the staggered reading, or a required
cell that is missing or listed twice. `fluxProbeBox` refuses an invalid surface and a contract
with other component positions too.

**Summation.** The terms (`firstTerm_m`, `secondTerm_m`) and the sums of the magnitudes of their
summands (`firstTermAbsoluteSum_m`, `secondTermAbsoluteSum_m`) are compensated sums
[ogita2005AccurateSumDot, Algorithms 3.1 and 4.1], computed with `CompensatedSums<4>` of
`CompensatedSums.h`. The sums run over \f$R\f$ in a fixed order, \f$i_a\f$ outer and \f$i_b\f$
inner. The result therefore depends neither on the order of cells
and channels in the record nor on the rank count. The magnitude sums give the scale of the
cancellation, which is large in a near field. They are not a flux.
`spectralFlux(record, surface, true)` also returns both summands of every cell of \f$R\f$
(`FluxSpectrum::summand`).

**Difference of two runs.** Two runs, one in the incident medium and one with the structure, give
the transform of the scattered field as the difference of their transforms on the surface
[oskooi2013sources, section 4.3]. `subtract(a, b)` forms this difference in `a`, and
`spectralFlux` of the difference is the scattered flux. `subtract` throws `std::invalid_argument`
unless both records hold complete values and agree exactly in the gate, \f$\Delta t\f$, the
window, the `LevelContract` with `phiIsZero_m`, the frequencies, the channels with their labels
and offsets, and the cell indices in the same order on the same origin and spacing.

**Cost.** Per frequency, `spectralFlux` reads six complex values per cell of \f$R\f$. With the
summands it allocates
\f$2F\lvert R\rvert\f$ doubles. It uses no device memory and writes no file.

## Potential invariants (`FieldEnergy.h`)

`potentialEnergy(solver)` returns an `EnergyRecord` with the vector invariant \f$W_A\f$
(`vector_m`) and the scalar invariant \f$W_\Phi\f$ (`scalar_m`) of the O1-VS update.
For a pointwise material law, with \f$a\f$,
\f$b\f$ the vector parts and \f$\phi\f$, \f$\phi'\f$ the scalar parts of `A_n` and `A_nm1`,
\f[W_A=\frac{\Delta V}{2}\sum_{\mathrm{owned}}\Bigl[\sum_d\varepsilon_d\Bigl(\frac{a_d-b_d}{\Delta t}\Bigr)^2
   +\sum_d(C_ha)_d(C_hb)_d+\frac{g(a)\,g(b)}{\chi}\Bigr],\f]
\f[W_\Phi=\frac{\Delta V}{2}\sum_{\mathrm{owned}}\Bigl[\chi\Bigl(\frac{\phi-\phi'}{\Delta t}\Bigr)^2
   +\sum_d\varepsilon_d(D_d^+\phi)(D_d^+\phi')\Bigr],\f]
with \f$\Delta V=h_xh_yh_z\f$, the face permittivity \f$\varepsilon_d\f$ and the gauge coefficient
\f$\chi\f$ that the solver evolves (`ChdrSolver::o1vsOperator()`), the backward divergence
\f$g=G(\varepsilon a)\f$ of the face-weighted vector potential, the forward differences
\f$D_d^+\f$ and the forward curl \f$C_h\f$ [chew2014generalizedgauge, Eqs. (15)-(18);
ryu2016potentialfdtd, Appendix A]. Without a smoothing treatment \f$\varepsilon_d\f$ is the
harmonic face mean, and for the uniform gauge coefficient \f$\chi=\alpha\varepsilon^2\f$ with the
cell permittivity. \f$C_ha\f$ and \f$C_hb\f$ are the raw magnetic fields of the two slots. These are the
cross-level invariants of the leapfrog update [kreiss2002SecondOrderWave, section 2, form before
Eq. (2.10)], specialized to the masses and stiffness of Chew's equations
[chew2014generalizedgauge, Eqs. (16)-(18)]. After solve \f$k\f$, \f$W_A\f$ is labelled
\f$(k-1/2)\Delta t\f$ (`vectorTime_m`) and \f$W_\Phi\f$ \f$k\Delta t\f$ (`scalarTime_m`).

Without sources in a periodic box both invariants are constant for any two-level data; no initial
gauge constraint is assumed. Their drift therefore measures the round-off of the update and of
the sum, also for random histories. With Mur faces the same sums are diagnostics, not conserved
quantities: they include the boundary samples but no flux term. \f$W_A\f$ and \f$W_\Phi\f$ are
not in general the field energy: \f$W_A\f$ pairs the magnetic fields of two adjacent slots,
contains the gauge term \f$g(a)g(b)/\chi\f$, and its first term omits the scalar-gradient part of
E. With \f$\phi=0\f$ and zero gauge residual, \f$W_A\f$ equals the Yee electric energy plus the
cross-level magnetic product [sakkaplangkul2021YeeDispersiveMedia, section 4.1, Theorem 4.1,
Remark 4.2, Eq. (56)]; `PlaneInterface.Normal` checks this equality to \f$10^{-12}\f$ against an
independent sum. `apps/planar-interface/PlanePulse.h` uses \f$W_A\f$ as the positive reference of
its drift record.

Each `EnergyParts` splits its sum into `vacuum_m` and `dielectric_m`; `total()` adds them. A term
at the scalar position is dielectric when its cell permittivity differs from one, a face term
when \f$\varepsilon_d\ne1\f$, and an edge term when the face permittivity differs from one on
one of the four cell faces that contain the edge (`energyDetail::edgeCountsAsDielectric()`).
For the harmonic face permittivity this holds exactly if one of the four adjoining cells is
dielectric, apart from rounding, so both interfaces of a dielectric slab count as dielectric.
With the treatment `Diagonal` the face permittivity beside a cut cell can differ from one on a
single cell face. `absolute_m` sums the magnitudes of the elementary terms: a cancellation
scale, not an energy.

The rounding-error bound of a plain sum grows with the number of terms times the sum of their
magnitudes [jeannerod2013ImprovedErrorBounds, section 1, Eq. (1.5)]; for many cells it can exceed
the drift that a conservation check must resolve. All sums are therefore compensated, with the six
slots of `CompensatedSums<6>` (`CompensatedSums.h`): TwoSum keeps the rounding residual of each
addition [ogita2005AccurateSumDot, Algorithm 3.1], and the residuals are added in a cascade
[ogita2005AccurateSumDot, Algorithm 4.1]. The Kokkos reduction joins two partial sums by adding
the leading value and the residual of each slot of one to the other. MPI may change
the evaluation order of a reduction and advises gathering the operands when the order matters
[mpi2023Standard41, section 6.9.1, p. 226]. `MPI_Allgather` therefore collects twelve doubles per
rank, and every rank merges them in increasing rank order, so the record is identical on every
rank. Compensation reduces, but does not remove, the dependence on the partition.

`potentialEnergy` throws `std::invalid_argument` unless the solver uses `MaterialFormulation::O1VS`,
which requires the Standard stencil, the staggered reading and R2. Both potential slots need
valid halos. The function takes the law from `ChdrSolver::o1vsOperator()` and
`ChdrSolver::coupledAction()`. It uses one device reduction over owned cells and one
`MPI_Allgather`. With a diagonal law it allocates no field. For a coupled law see
“Measurements with a coupled permittivity matrix” below.

## Aligned field energy (`AlignedFieldEnergy.h`)

`alignedFieldEnergy(solver, owner)` approximates the electromagnetic energy at one time,
\f$\tfrac12\int(\varepsilon\lvert\mathbf E\rvert^2+\lvert\mathbf B\rvert^2)\,dV\f$ in normalized
units with unit permeability [ellingson2020ElectromagneticsVol2, section 3.1, Eqs. (3.20),
(3.22)], for a diagonal material law by
\f[W_h=\frac{\Delta V}{2}\sum_{\mathrm{owned},d}\varepsilon_dE_d^2
   +\frac{\Delta V}{2}\sum_{\mathrm{owned},d}\overline B_d^{\,2}.\f]
\f$W_h\f$ is the quantity to compare with a field energy; \f$W_A\f$ is the quantity that the
update conserves. Each square is sampled at its own component position: E on positive faces with
the face permittivity of the solver, \f$\overline{\mathbf B}\f$ on edges. These are separate volume
sums, not an energy density at a common point; the component-wise sums follow the discrete inner
products of [sakkaplangkul2021YeeDispersiveMedia, section 3, Eq. (30)]. "Aligned" refers to time
only: after solve \f$k\f$ the staggered R2 output is
\f$\overline{\mathbf B}=(C_h\mathbf A[k]+C_h\mathbf A[k-1])/2\f$ at the electric-field time
\f$(k-1/2)\Delta t\f$ [fallahi2020mithra20fullwavesimulation, Eqs. (3.50)-(3.52)]. Mur boundary
samples receive the full volume weight, without boundary quadrature weights or flux. \f$W_h\f$ is
not asserted to be conserved.

The magnetic part of \f$W_h\f$ exceeds the cross-level product in \f$W_A\f$ by
\f[\frac{\Delta V}{8}\sum_{\mathrm{owned},d}\bigl[(C_ha)_d-(C_hb)_d\bigr]^2\ge0\f]
(deduction by expanding the square of the mean; the cross-level form is that of
[sakkaplangkul2021YeeDispersiveMedia, section 4.1, Eq. (56)]). For a resolved field of angular
frequency \f$\omega\f$ the difference is of relative order \f$(\omega\Delta t)^2\f$ (deduction by
Taylor expansion). `Movies.InitialFields` checks \f$W_h\ge W_A\f$ for a TE start state with
\f$\phi=0\f$.

The function throws `std::invalid_argument` unless the solver uses the staggered reading and R2;
it does not require O1-VS. The fields must be reconstructed for the current state, and `owner`
must be the solver's material. For a solver with O1-VS the function checks this and throws
`std::invalid_argument` for another owner: it compares the allocation of the owner's cell
permittivity with the one that the update holds. The solver supplies the coupled law.
For a diagonal law the function reads the face permittivities from the owner.
The first request of a harmonic coefficient is collective and allocates it.
The call launches one plain-sum reduction and one `MPI_Allreduce` and returns the same value on
every rank. Its
summation order is not fixed, so the last bits can depend on the decomposition (deduction from
[mpi2023Standard41, section 6.9.1]).

`FieldRunOutput::writeDiagnostics` (`opt-in/output/FieldRunOutput.h`) calls both energy functions, and rank
zero appends one row to `energy.csv`. The first line is `# ` and the case metadata; the header is
`step,time,vacuum,dielectric,total,scalar,absolute,field_energy`. `time` is `vectorTime_m`, the
electric-field time \f$(k-1/2)\Delta t\f$ of \f$W_A\f$ and \f$W_h\f$. `vacuum`, `dielectric`,
`total` and `absolute` belong to \f$W_A\f$, `scalar` is \f$W_\Phi\f$ at \f$k\Delta t\f$, and
`field_energy` is \f$W_h\f$. No column includes the flux through open faces. A nonfinite
\f$W_A\f$ or \f$W_h\f$ stops the run with `std::runtime_error`.

## Measurements with a coupled permittivity matrix (`CoupledProduct.h`, `CoupledResiduals.h`)

A smoothing treatment can couple the cell faces of a cut cell. The permittivity is then the
symmetric positive definite matrix \f$M=B^{1/2}SHSB^{1/2}\f$ of `material::CoupledAction`
(`core/material/CoupledAction.h`), with a diagonal \f$B\f$ and at most one factor per cut cell.
The pointwise product \f$\varepsilon_dF_d\f$ of the sections above becomes the product
\f$MF\f$. Both energies and the residual evaluator of E25 and E28 use these products when
`ChdrSolver::coupledAction()` is non-null.

`potentialProduct(action, potential, product)` writes \f$Ma\f$ for the vector part \f$a\f$ of a
potential level, and `velocityProduct(action, now, before, dt, product)` writes \f$Mv\f$ for
\f$v=(a-b)/\Delta t\f$. Both form the diagonal product \f$B_dF_d\f$ in every allocated cell,
then apply the factors, then exchange the halo once. `CoupledAction::apply()` multiplies the
owned cell faces only. A backward divergence in the first cell of an open axis reads the cell
face below this cell, which is a ghost beyond the boundary. No cell of the three outer layers
of an open axis has a factor (`material::leaveOpenMarginUncut()`), so \f$B_dF_d\f$ is \f$MF\f$
in this ghost. The velocity is formed before the product. Without underflow and overflow a
rounded value has a relative error of at most the unit roundoff
[jeannerod2013ImprovedErrorBounds, Eq. (1.1)]. The errors of two stored products \f$Ma\f$ and
\f$Mb\f$ therefore enter \f$(Ma-Mb)/\Delta t\f$ divided by \f$\Delta t\f$, and they can
dominate this difference for two close levels (deduction). Forming \f$v\f$ first avoids the
subtraction of two rounded products.

`electricProduct(action, electric, product)` writes \f$ME\f$ for the electric field. It does
not take the ghosts of \f$E\f$ as valid, so it copies the field and calls
`CoupledAction::apply()`. Its product is valid in the owned cells and in the ghosts of other
ranks and of periodic images, and not in a ghost beyond an open boundary. The aligned energy
and the residual of Gauss's law use this function.

`CoupledGaugeFormula` and `CoupledGaussFormula` return, for one owned cell,
\f[G^n=\sum_dD_d^-(MA^n)_d+\chi\,\frac{\phi^{n+1/2}-\phi^{n-1/2}}{\Delta t},\qquad
   \Gamma^{n-1/2}=\sum_dD_d^-(ME^{n-1/2})_d-\rho^{n-1/2}\f]
as an `Expression` with value and scale, for `reduceResidual()`. The sum of the backward
differences \f$D_d^-\f$ is the divergence of the staggered placement [ryu2016potentialfdtd,
Appendix A, Eq. (23) with the difference of Eq. (20)]. Each formula reads a stored product.
The scale counts a component of the product as one term: it is the sum of the magnitudes of
the six components, each divided by its mesh spacing, and of the other terms. For a matrix
without a factor this is the scale of the pointwise formula. The two ratios of
`ResidualMetrics` therefore measure the cancellation in the divergence and in the sum with the
other terms. They do not bound the rounding error inside \f$MF\f$, where the contributions of
the six cell faces of a cut cell to one component can cancel. So the ratio of one cell is no
rounding ratio where the divergence reads a cell face of a cell with a factor. `cell_m` is the
largest ratio over the evaluated cells, and is no rounding ratio when one of them is such a
cell. The product \f$ME\f$ of `electricProduct()` is not valid in a ghost beyond an open
boundary, so \f$\Gamma\f$ is valid in a cell that is not the first one of an open axis.

`energyDetail::coupledSums()` of `FieldEnergy.h` returns the six sums of the two potential
invariants with
\f[\frac{2W_A}{\Delta V}=\sum_{\mathrm{owned}}\Bigl[\sum_d\bigl(v_d(Mv)_d+(C_ha)_d(C_hb)_d\bigr)
   +\frac{g(a)\,g(b)}{\chi}\Bigr],\qquad g(a)=\sum_dD_d^-(Ma)_d,\f]
\f[\frac{2W_\Phi}{\Delta V}=\sum_{\mathrm{owned}}\Bigl[\chi\Bigl(\frac{\phi-\phi'}{\Delta t}\Bigr)^2
   +\sum_d(D_d^+\phi)(MD^+\phi')_d\Bigr].\f]
These are the invariants of the section "Potential invariants" for a symmetric positive
definite \f$M\f$. The vector equation has the mass \f$M\f$ and the symmetric stiffness
\f$C_h^TC_h+(D^-M)^T\chi^{-1}(D^-M)\f$, and the conserved form needs a real symmetric matrix
alone (deduction from [kreiss2002SecondOrderWave, section 2, form before Eq. (2.10)], applied
to \f$M^{1/2}a\f$). The function evaluates \f$g(b)=g(a)-\Delta t\sum_dD_d^-(Mv)_d\f$. The
term \f$v_d(Mv)_d\f$ of one cell face has no sign: only the sum of these terms over all cell
faces of the mesh is not negative, and positive for a nonzero \f$v\f$. The split into vacuum
and dielectric is a convention that the totals do not depend on. A cell term follows the
permittivity at the cell center and a face term the diagonal, \f$B_d\ne1\f$, so a cell face of
a cut cell with \f$B_d=1\f$ counts as vacuum. An edge term is dielectric when the diagonal
differs from one on one of the four cell faces that contain the edge
(`energyDetail::edgeCountsAsDielectric()`). `energyDetail::Reduction` applies the same function
to its face permittivity, so a law without a factor has the same split in both reductions.

`alignedEnergyDetail::coupledSum()` of `AlignedFieldEnergy.h` returns
\f$\sum_d(E_d(ME)_d+\overline B_d^{\,2})\f$ over the owned cells of all ranks, with the
time-aligned magnetic field \f$\overline B\f$ of the section above.

`coupledSums()` allocates three face fields for \f$Ma\f$, \f$Mv\f$ and \f$MD^+\phi'\f$ and
releases them on return. With factors each product makes four halo exchanges of a field with
three components. The aligned energy uses one temporary field for the product with E.
The residual evaluator of E25 and E28 reuses one field for the products with A and E.
The products and reductions are collective, also on a rank without a factor.

## Tests

`tests/opt-in/diagnostics` builds the executable `test-chdr-diagnostics` when `IPPL_ENABLE_CHDR`,
`BUILD_TESTING` and `IPPL_ENABLE_UNIT_TESTS` are on. It includes support headers from
`tests/core/solver`. Configure the build as in `core/solver/README.md`, then:

```sh
cmake --build build --parallel 2 --target test-chdr-diagnostics
ctest --test-dir build --no-tests=error -R '^chdr\.diagnostics\.' --output-on-failure -j1
```

Most suites have a `.serial` entry and, with an MPI launcher, a `.mpi2` entry on two ranks.
The energy suite runs on two ranks and includes a one-rank replay; the Mur-layer refusals and
the compensated sums run only on one rank. The probe rank comparison runs its gate checks at both rank counts. All
entries use one OpenMP thread per rank and the labels `chdr;diagnostics;unit`, plus `mpi` for two
ranks and `probe;mpi` for `chdr.diagnostics.probe.ranks`. The timeout is 60 s, except for
`chdr.diagnostics.probe.ranks`, which runs the probe suite on one rank and on two ranks in two
subprocesses of 60 s each under a 150 s limit. The suites print
their measured maxima; `ctest -V` shows them.

| CTest entry | Test file and filter | Main checks |
|---|---|---|
| `chdr.diagnostics.energy.mpi2` | `test_interface_energy.cpp`, `InterfaceEnergy.*` | O1-VS dielectric slab, \f$\varepsilon=2.13\f$, random histories, 50 source-free steps: relative drift of \f$W_A\f$ and \f$W_\Phi\f$ at most \f$10^{-12}\f$; against a run on `MPI_COMM_SELF`, bitwise equal histories and energy parts within \f$10^{-14}\f$ of the initial total; decomposition normal and tangential to the slab. `alignedFieldEnergy` accepts the `MaterialOwner` of an O1-VS solver, refuses a second owner with the same map without deriving a field of it, and does not examine the owner of a solver without O1-VS |
| `chdr.diagnostics.coupled-measurements` | `test_coupled_measurements.cpp`, `CoupledMeasurements.*` | Coupled permittivity matrices of a tilted slab, an ellipsoid and a shifted slab in a periodic box and of a tilted slab in a box with an open z axis, on rectangular cells, with each split axis and, for these four, a stored gauge coefficient that changes from cell to cell. For \f$E=M^{-1}\mathcal D\f$ and \f$\rho=D^-\mathcal D\f$ of a random \f$\mathcal D\f$ the residual of Gauss's law is at most \f$10^{-12}\f$ of its largest scale, and so is the gauge residual for \f$A=M^{-1}\mathcal D\f$ with the scalar potential that the gauge demands; a value added to the charge of one cell is the largest residual, with a negative sign; the scale of each residual equals its definition to \f$10^{-13}\f$. The vacuum and the dielectric part of both invariants of `coupledSums()` and its two sums of magnitudes equal the sums that the test forms from the definition of the regions, to \f$10^{-12}\f$ of the magnitude sums, and `coupledSum()` equals its two inner products for fields that are not zero in the ghosts. For a matrix without a factor in a box with three open axes, with the uniform gauge coefficient and potentials that are not zero in the ghosts beyond the boundary, the product of `potentialProduct()` has the bits of \f$B_da_d\f$ in every allocated cell, the six sums equal those of `energyDetail::Reduction`, and the gauge residual equals the pointwise formula and `solver::staggeredDivergence()` its definition, with its sign, in every owned cell. For the projected face permittivity of `Diagonal` with the ellipsoid in a periodic box, the six sums of `coupledSums()` without a factor equal those of `energyDetail::Reduction`; the test counts the edges whose region one of the four cell faces alone decides and requires at least one. On two ranks with the split along x the factors of the shifted slab lie on one rank |
| `chdr.diagnostics.monitors` | `test_monitors.cpp`, `ChdrMonitors.*` | Collocated random and Nyquist data, R1, R2 and R2Prime, Standard and NonStandard: magnetic divergence and Faraday at most \f$10^{-12}\f$; a planted E error is detected; exact zeros for zero data; planted continuity values; continuity unavailable after gaps and reloads |
| `chdr.diagnostics.monitor-records` | `test_monitor_records.cpp`, `ChdrMonitorRecords.*` | Collocated `gauss_m` at most \f$10^{-12}\f$ for each reconstruction and stencil; result unchanged after a live-source overwrite |
| `chdr.diagnostics.probe` | `test_probe.cpp`, `FourierProbe.*` | Refusals, gate order, FMA phase against an integer reference, Hann weights and sums, collective ownership failure (two ranks only), current channel against the source written before each solve |
| `chdr.diagnostics.mur-layer-refusals.serial` | `test_mur_layer.cpp`, `MurLayer.ProbeAndMonitorRefusals` | In both readings, field and current probes refused on the outermost Mur layer and potentials accepted there; `Monitors` refused on a layout with a nonperiodic axis |
| `chdr.diagnostics.probe_wiring` | `test_probe_full.cpp`, four `FourierProbeSpectra` tests | Label-shift factor \f$e^{i\pi\nu}\f$; channel labels and coordinates for each supported reading and reconstruction; staggered plane against the closed form; `SolverFourierProbe` on an evolving mode in five solver configurations |
| `chdr.diagnostics.probe.ranks` | `compare_probe_ranks.py`, `test_probe_full.cpp`, `FourierProbeSpectra.FrozenGatesAndNaNGhosts` | On one and two ranks: two planes (rectangle and Hann) and six points over 100000 steps with NaN in every halo, each value within \f$10^{-12}R\f$ of a long-double closed form; a wrong half-step label differs by at least \f$10^{-6}R\f$; the outputs at both rank counts agree within \f$10^{-14}R\f$ |
| `chdr.diagnostics.spectral-flux` | `test_spectral_flux.cpp`, `SpectralFlux.*` | Hand-made records of a sampled plane wave with free complex amplitudes, three normals, both orientations and reversed cell order: both terms within \f$10^{-13}\f$ of their magnitude sums; refusals, also of the collocated reading; exact `subtract`. O1-VS solver, \f$\varepsilon=2.13\f$, staggered R2, lattice plane wave over two periods, three cross-sections: both terms within \f$10^{-14}\f$ of the lattice value, flux at an empty bin below \f$10^{-28}\f$ of the magnitude sums; on two ranks the layers \f$i_S\f$ and \f$i_S+1\f$ normal to x lie on different ranks |
| `chdr.diagnostics.compensated-sums.serial` | `test_compensated_sums.cpp`, `CompensatedSums.*` | The terms \f$1\f$, \f$10^{100}\f$, \f$1\f$, \f$-10^{100}\f$ give 0 in plain addition and exactly 2 compensated; `merge` of two partial sums gives the same 2, and a second slot keeps its own exact sum |

\f$R=\Delta t\,S_1\sum_s\lvert a_s\rvert\f$ bounds the transform of the test signal with tone
amplitudes \f$a_s\f$ (deduction from [oskooi2010meep, Eq. (6)] and
[heinzel2002SpectrumSpectralDensity, Eq. (19)]). `chdr.diagnostics.probe.ranks` runs
`FourierProbeSpectra.FrozenGatesAndNaNGhosts` on one and on two ranks with `CHDR_PROBE_OUTPUT` set.
Rank zero writes `# communicator_size N` and one line per value: probe, cell, channel, frequency,
\f$R\f$, real and imaginary part. The script requires that the test passes in both runs,
complete coverage (262 cells, 11 channels, 6 frequencies), identical \f$R\f$, finite values and a
difference of at most \f$10^{-14}R\f$; it reports bitwise equality but does not require it.
Without Python3 or an MPI launcher the entry is registered as skipped, with the label
`unavailable`. The cache variable
`CHDR_DIAGNOSTICS_RECORD_ROOT` (default `build/demos/chdr/tests/opt-in/diagnostics/runs`) sets the
record directory; the comparison writes `probe-ranks1.txt`, `probe-ranks2.txt` and their logs to
its subdirectory `probe-ranks`.

Other tests use the diagnostics with the solver:

- `ChdrStaggered` (`chdr.solver.staggered.*`): staggered identities, `gauss_m` and continuity.
- The vacuum convergence suites (`chdr.solver.convergence.*`, `chdr.solver.long.Convergence.*`):
  identities on the last step.
- `RankCases` (`chdr.solver.rank_cases.*`) and `LongGaugeGrowth`
  (`chdr.solver.long.GaugeGrowth.*`): residuals of seam cases, gauge norm over ten periods.
- `MediumGuard` (`chdr.solver.medium.Guard.*`) and `O1VS.Refusals` (`chdr.solver.formulation.o1vs.*`):
  monitor acceptance at \f$\varepsilon=1\f$, \f$\alpha=1\f$ and refusal otherwise.
- `PlaneInterface.Normal` (`chdr.interface.normal`): \f$W_A\f$ against an independent Yee sum.
- `Movies.InitialFields` (`chdr.interface.movies.unit.*`): \f$W_h\ge W_A\f$ for a TE start state.
- `SmoothingResiduals` (`chdr.solver.formulation.o1vs.*`): `potentialProduct` in the gauge residual
  and in the residual of Gauss's law of a coupled law, and `potentialEnergy` in the invariants of
  the update.
- The checks of E25 (`chdr.experiments.e25.checks`): `potentialEnergy` and `alignedFieldEnergy` of
  a coupled law after one solve, against the work of the source.

## Library references

The citation keys used in this README and in the headers of this directory identify these works:

- `fallahi2020mithra20fullwavesimulation`: Arya Fallahi (2020), [MITHRA 2.0: A Full-Wave Simulation Tool for Free Electron Lasers][fallahi].
- `christlieb2024GaugeConserving`: Andrew J. Christlieb, William A. Sands and Stephen R. White (2025), [A Particle-in-Cell Method for Plasmas with a Generalized Momentum Formulation, Part III: A Family of Gauge Conserving Methods][gauge].
- `chew2014generalizedgauge`: Weng Cho Chew (2014), [Vector Potential Electromagnetic Theory with Generalized Gauge for Inhomogeneous Anisotropic Media][chew].
- `ryu2016potentialfdtd`: Christopher J. Ryu, Aiyin Y. Liu, Wei E. I. Sha and Weng Cho Chew (2016), [Finite-Difference Time-Domain Simulation of the Maxwell–Schrödinger System][ryu].
- `clemens2001FiniteIntegration`: Markus Clemens and Thomas Weiland (2001), [Discrete Electromagnetism with the Finite Integration Technique][fit].
- `trefethen1996FiniteDifferenceSpectral`: Lloyd N. Trefethen (1996), [Finite Difference and Spectral Methods for Ordinary and Partial Differential Equations][trefethen].
- `schneider2010UnderstandingFdtd`: John B. Schneider (2010), [Understanding the Finite-Difference Time-Domain Method][schneider]; equation and printed-page references use the author PDF dated 2026-03-22.
- `jeannerod2013ImprovedErrorBounds`: Claude-Pierre Jeannerod and Siegfried M. Rump (2013), [Improved Error Bounds for Inner Products in Floating-Point Arithmetic][roundoff].
- `oskooi2010meep`: Ardavan F. Oskooi et al. (2010), [Meep: A Flexible Free-Software Package for Electromagnetic Simulations by the FDTD Method][meep].
- `oskooi2013sources`: Ardavan Oskooi and Steven G. Johnson (2013), [Electromagnetic Wave Source Conditions](https://arxiv.org/abs/1301.5366), chapter 4 of *Advances in FDTD Computational Electrodynamics: Photonics and Nanotechnology*, Artech House.
- `heinzel2002SpectrumSpectralDensity`: Gerhard Heinzel, Albrecht Rüdiger and Roland Schilling (2002), [Spectrum and Spectral Density Estimation by the Discrete Fourier Transform (DFT), Including a Comprehensive List of Window Functions and Some New Flat-Top Windows][window].
- `kreiss2002SecondOrderWave`: Heinz-Otto Kreiss, N. Anders Petersson and Jacob Yström (2002), [Difference Approximations for the Second Order Wave Equation](https://doi.org/10.1137/S0036142901397435), SIAM J. Numer. Anal. 40, 1940–1967.
- `ogita2005AccurateSumDot`: Takeshi Ogita, Siegfried M. Rump and Shin'ichi Oishi (2005), [Accurate Sum and Dot Product](https://doi.org/10.1137/030601818), SIAM J. Sci. Comput. 26, 1955–1988.
- `mpi2023Standard41`: Message Passing Interface Forum (2023), [MPI: A Message-Passing Interface Standard, Version 4.1](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf).
- `sakkaplangkul2021YeeDispersiveMedia`: Puttha Sakkaplangkul and Vrushali A. Bokil (2021), [Convergence Analysis of Yee-FDTD Schemes for 3D Maxwell's Equations in Linear Dispersive Media](https://doi.org/10.4208/ijnam.v18.n4.p524), Int. J. Numer. Anal. Model. 18, 524–568.
- `ellingson2020ElectromagneticsVol2`: Steven W. Ellingson (2020), [Electromagnetics, Vol. 2](https://doi.org/10.21061/electromagnetics-vol-2), Virginia Tech Publishing.
- `schuhmann2001DiscreteEnergyFIT`: Rolf Schuhmann and Thomas Weiland (2001), [Conservation of Discrete Energy and Related Laws in the Finite Integration Technique](https://doi.org/10.2528/PIER00080112), Progress In Electromagnetics Research 32, 301–316.

[fallahi]: https://arxiv.org/abs/2009.13645
[gauge]: https://arxiv.org/abs/2410.18414
[chew]: https://arxiv.org/abs/1406.4780
[ryu]: https://doi.org/10.1109/JMMCT.2016.2605378
[fit]: https://doi.org/10.2528/PIER00080103
[trefethen]: https://people.maths.ox.ac.uk/trefethen/pdetext.html
[schneider]: https://eecs.wsu.edu/~schneidj/ufdtd/
[roundoff]: https://doi.org/10.1137/120894488
[meep]: https://doi.org/10.1016/j.cpc.2009.11.008
[window]: https://hdl.handle.net/11858/00-001M-0000-0013-557A-5
