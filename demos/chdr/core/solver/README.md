# ChDR potential solver

`ChdrSolver<Base>` in `core/solver/ChdrSolver.h` extends IPPL's Standard and
NonStandard potential solvers in normalized units. It supplies field reconstruction,
time labels and the optional timestep setter. Without a material owner, its
update remains the inherited vacuum step. A bound material selects its update
through the host formulation interface.

The residual monitors, the Fourier probe and the field energies are opt-in
diagnostics under `demos/chdr/opt-in/diagnostics`, documented in the README there.
`ChdrSolver` is under `demos/chdr/core/solver`; shared boundary operators are in
`src/MaxwellSolvers`.

`ChdrSolver` supports **both spatial readings**; applications select their
sampling convention explicitly. The supported common-time contract is
R2; R2Prime is its relabelled equivalence experiment, and R1 is the inherited
regression/control. Homogeneous dielectric materials, dielectric interfaces
with `MaterialFormulation::O1VS` and mixed periodic/Mur boundaries are
supported. Particles require further work.

The constructor requires an explicit reconstruction. Select `EBReconstructionConvention::R2`
for the common-time contract. Both collocated and staggered routes are retained
as selectable implementations for later material and sourced applications; the
choice for a particular result will follow its benchmarks. `ChdrSolver`
supports Standard and NonStandard in the collocated reading, and Standard
in the staggered reading. Record the selected `SpatialDiscretization` and stencil with every result.

## Homogeneous material

Construct `chdr::material::MaterialOwner` on the fields' mesh and layout, then pass
it after the explicit reconstruction and spatial reading in the solver constructor.
`FormulationParameters` selects `MaterialFormulation::Homogeneous` and `alpha_m = 1` by
default. The guard requires `alpha_m = 1`, the Standard stencil and a finite constant
relative permittivity \f$\varepsilon\ge1\f$. This is the value sampled into the
owner's `epsilon()` field, not a derived coefficient. Homogeneity is checked
over owned samples across all ranks; halo copies do not contribute statistics.
The guard reads cached rank-identical statistics before
the base constructor enters collective operations. Nonuniform maps are permanently
outside this formulation's validity. `MaterialFormulation::O1VS` is the
formulation for them. It has its own guard, update and bounds
(`formulation/MaterialFormulation.h`, `formulation/O1VSUpdate.h`) and requires
the Standard stencil, the staggered reading and R2.

The four potential components are \f$\psi=(\phi,\mathbf A)\f$, and the corresponding
physical source remains \f$(\rho,\mathbf J)\f$. For unit permeability,
\f$\partial_t^2\psi=\varepsilon^{-1}\nabla^2\psi+
(\rho/\varepsilon^2,\mathbf J/\varepsilon)\f$
[chew2014generalizedgauge, section 2, Eqs. (11)–(13)]. `HomogeneousUpdate` copies
\f$(\rho/\varepsilon,\mathbf J)\f$ into its own source field and calls the inherited
kernel with \f$\Delta t/\sqrt\varepsilon\f$ (deduction by substitution).
`ChdrSolver` restores the physical timestep and source binding on every exit path;
all time labels and reconstructions use the physical step. Unit permittivity
therefore reproduces the vacuum path bit for bit. The workspace stores four doubles
per allocated cell. Each step launches one device copy/scaling kernel over owned
cells, with no additional MPI exchange.

`maxStableTimeStep()` returns the Standard vacuum bound multiplied by
\f$\sqrt\varepsilon\f$ [fallahi2020mithra20fullwavesimulation, Eq. (3.20), with
medium speed]. `setSafetyFactor()` uses that bound. Construction retains the
inherited default timestep; select the desired safety factor before loading
histories. `Monitors` refuses a material solver unless its permittivity and its
gauge parameter are one, because its residual identities are vacuum identities
(`opt-in/diagnostics/README.md`). Medium convergence tests evaluate their own
gauge and Gauss norms.

Mesh, layout and source/output owners must retain their addresses for the
`ChdrSolver` instance's lifetime. The material owner is borrowed only during construction; the update
retains its scalar value and private workspace. Record `formulationName()`,
`formulationParameters().alpha_m` and `homogeneousPermittivity()` beside stencil,
spatial reading and reconstruction. Medium tests cover source scaling, phase,
stability and continuum convergence using independent expected values in
`tests/core/solver/accuracy/MediumOracles.h`. Rank comparisons repeat the same update on one and two ranks.

## Periodic and Mur boundaries

`BoxSetup.h` constructs boxes with independent periodic axes. Its default is
periodic in every direction. These flags select the layout's exchange topology,
not an electromagnetic boundary condition. `ChdrSolver` selects Mur conditions
on the two global faces normal to each nonperiodic axis. The following example
uses Mur faces normal to x, periodic y and z axes, and decomposition along z:

```cpp
using namespace chdr::solver;
auto fields = makeBoxFieldContainer({40, 4, 48}, {40., 4., 48.}, 2,
                                   {false, true, true});
initializeFieldStorage(fields);
ChdrSolver<StandardSolverPeriodic> solver(fields.getJ(), fields.getE(), fields.getB(),
    EBReconstructionConvention::R2, SpatialDiscretization::Staggered);
solver.setSafetyFactor(0.9);
```

`ChdrSolver` supports Mur faces with Standard only. Periodic NonStandard remains
available with the collocated reading. Source and output fields must refer to the
same mesh and layout objects, with one ghost layer. Every rank needs at least two
owned cells per axis; each nonperiodic axis needs at least three global cells.
Global indices start at zero.

`ChdrSolver` retains the alias names `StandardSolverPeriodic` and
`NonStandardSolverPeriodic` for existing callers, but both select `ippl::configured`.
`ChdrSolver` derives and validates the face description before constructing its base.
Direct library users construct `StandardFDTDSolver<..., ippl::configured>` or
`NonStandardFDTDSolver<..., ippl::configured>` with
`(source, electric, magnetic, const FDTDBoundary&)`. The `periodic` and `absorbing`
specializations accept only the three fields; `absorbing` selects Mur on every
face and rejects periodically wrapping layouts; it does not infer face kinds from
the layout. `boundary()` is read-only. There is no
`setBoundary()`; construct a new solver to change faces or speeds.

`FDTDBoundary` describes six faces. Face `2*d` is lower, and `2*d+1` is upper.
Periodic faces agree with the layout and occur in opposing pairs. Mur faces
use the second-order condition of Mur [mur1981AbsorbingBoundaryFdtd, section IV,
Eq. (16)]. Edges and corners use the compatibility conditions of
[bamberger1987SecondOrderCorner, section II, Eqs. (2.10)–(2.11)].

`MurSpeed::physical(v)` specifies a speed in the time coordinate of
`ChdrSolver::getDt()`, with vacuum propagation speed normalized to one.
For `Homogeneous`, let \f$n=\sqrt{\varepsilon_r}\f$: the potential update uses
\f$\Delta t_{\mathrm{update}}=\Delta t/n\f$
[chew2014generalizedgauge, section 2, Eqs. (11)–(13); `HomogeneousUpdate.h`].
The Mur coefficients depend on speed times timestep
[mur1981AbsorbingBoundaryFdtd, section IV, Eq. (16)]. `ChdrSolver` therefore
passes \f$nv\f$ to Mur, so that
\f$(nv)\Delta t_{\mathrm{update}}=v\Delta t\f$ (deduction).
Without homogeneous timestep rescaling, the conversion factor is one.

`MurSpeed::matched()` passes one to the Mur coefficient constructors.
This matches the unit-speed kernel used by `Homogeneous`, corresponding to
speed \f$1/n\f$ in the time coordinate of `getDt()`. With `O1VS` in a homogeneous
dielectric, use `MurSpeed::physical(1/n)` to match the physical-time update.
Pass the policy
after the spatial reading, or after the owner and formulation parameters for
a material solver. Material metadata and owner identity are validated before
reading permittivity; conversion and boundary validation finish before base
construction, not through a later setter.

Direct library callers supply `FDTDBoundary` speeds in the time coordinate of
the potential update; the library does not apply the conversion above. The
speed passed to each Mur face must be finite, positive and below \f$\sqrt{2}\f$.
This continuum guard is not a discrete stability proof
[trefethen1986OneWayWellPosed, Theorem 2, p. 424]. If Mur is selected on two or
three axes, all selected faces must use one common speed. The edge and corner
updates use it in the compatibility equations
[bamberger1987SecondOrderCorner, section II, Eqs. (2.10)–(2.11)]. The caller
matches it to the bulk speed. With Mur on one axis, its opposing faces may use
separate validated speeds. Entries for periodic faces are ignored.

Ghost cells are extra storage around each rank's owned subdomain. `fillHalo()`
supplies inter-rank ghosts and periodic-wrap ghosts. Separate boundary helpers
supply exterior ghosts beyond nonperiodic global faces. The outermost owned
cells at those faces are not ghosts: Mur updates those owned cells.

With Mur faces selected, each step updates interior cells, then the selected
Mur faces, edges and corners. It exchanges the completed potentials before
filling exterior physical ghosts. `fillOpenFaceGhosts()` uses
\f$g=3u_0-3u_1+u_2\f$, where the three samples start at the outermost owned
cell and proceed inward. This gives a second-order one-sided derivative through
the unchanged centred reconstruction [fornberg1988FiniteDifferenceFormulas,
Table 3, p. 704]. Axis sweeps include transverse ghosts to complete edge and
corner values. `loadHistory()` prepares both stored potential levels with the
same halo exchange and exterior-ghost rule.
After loading arrays directly, call `markHistoryLoaded()` and `prepareHistories()`
before reconstruction or stepping. Preparation does not apply Mur to loaded owned samples.

Material ghosts wrap along periodic axes and copy the nearest material sample
beyond nonperiodic global faces. The Fourier probe and the monitors have their
own rules for the outermost Mur layer and for nonperiodic layouts
(`opt-in/diagnostics/README.md`). Keep particle deposits off the Mur layer: its update does not consume
a source, and halo accumulation does not wrap deposits across nonperiodic
global boundaries.

`MurReflection`, `MurFieldReflection` and `MurReflectionRefinement` compare
propagating, grazing and evanescent modes with independent discrete reflection
values. `MurEdgeCornerFamilies` checks local edge/corner compatibility.
`MurStability` checks fixed long trajectories, not stability for arbitrary
initial data; `OpenBeam` compares a finite beam in an all-Mur box with a
reference run using periodic transverse axes and Mur faces normal to x. The
anisotropic medium reflection case is configured separately.

Tests labelled `record` also print dense three-mesh reflection tables, vacuum
gauge and Gauss residuals, the field error from an unfilled physical ghost, and
the drift from unrestricted initial boundary data. The positive potential
diagnostic in `MurStabilityRecords` is defined by its temporal differences and
spatial links; it is not a conserved energy. `OpenGaugeRecords` distinguishes
the closed physical layer from an interior comparison with the plane-wave
oracle. These records carry their own labels and normalization and impose no
additional acceptance bounds.

## Units and labels

Use normalized units \f$c=\epsilon_0=\mu_0=1\f$, with beam direction z and the
future interface normal x, with the dielectric on \f$x<0\f$. Electron charge is
negative in FEL-style source input. For conversion back to SI, \f$c\f$, \f$\epsilon_0\f$
and \f$\mu_0\f$ in the formulas below denote their SI vacuum values. Given a
length scale \f$L_0\f$ and potential scale \f$\Phi_0\f$, the conversions are
\f$\mathbf x_{\rm SI}=L_0\mathbf x\f$,
\f$t_{\rm SI}=L_0t/c\f$,
\f$\phi_{\rm SI}=\Phi_0\phi\f$,
\f$\mathbf A_{\rm SI}=\Phi_0\mathbf A/c\f$,
\f$\mathbf E_{\rm SI}=\Phi_0\mathbf E/L_0\f$,
\f$\mathbf B_{\rm SI}=\Phi_0\mathbf B/(cL_0)\f$,
\f$\rho_{\rm SI}=\epsilon_0\Phi_0\rho/L_0^2\f$,
\f$\mathbf J_{\rm SI}=\epsilon_0c\Phi_0\mathbf J/L_0^2\f$.
These are dimensional substitutions into the potential equations of
[Fallahi, section 3.1.1, Eqs. (3.6)–(3.9)][fallahi]. No SI input adapter is
implemented here.

After k completed solves, `A_n` contains slot k and `A_nm1` slot k-1.
Component zero is the scalar potential; components 1–3 are the vector
potential. The source field stores charge density followed by current.
The caller loads both histories and the source at their declared labels.
Sources present before solve k+1 are those of slot k. Initialization resets
history, so initialize before loading it.

The entries below are half-step offsets m relative to k: the time is
\f$(k+m/2)\Delta t\f$. `LevelContract` owns these labels. The R2 labels follow
[Fallahi, sections 3.1.2, 3.1.4, 3.2.2][fallahi] and
[Christlieb et al., Eqs. (25)–(29)][gauge]. R2Prime shifts the scalar-potential
and charge slots by one step while retaining the same reconstructed fields
when its histories are consistent (deduction from the componentwise update).

Bitwise R2/R2Prime equality assumes matching floating-point contraction in both
kernels; changing the rounded operation sequence can change the result
[Jeannerod and Rump, Eqs. (1.1)–(1.2)][roundoff]. The tests retain bitwise assertions.
Only a demonstrated, recorded contraction difference permits the fallback
\f$\max\lvert E_{\mathrm{R2}}-E_{\mathrm{R2Prime}}\rvert
\le 10^{-15}\max\lvert E_{\mathrm{R2}}\rvert\f$.
Both maxima cover owned cells, components and ranks, rather than normalizing each
component separately. Record the architecture and contraction flags with any fallback.

| Quantity | R1 | R2 | R2Prime |
|---|---:|---:|---:|
| Vector potential, current | 0 | 0 | 0 |
| Scalar potential, charge | 0 | +1 | −1 |
| Electric field | mixed: −1 and 0 | −1 | −1 |
| Output magnetic field | 0 | −1 | −1 |
| Raw magnetic field | 0 | 0 | 0 |

R1 electric output has no single time label for a time-dependent scalar
potential. A probe channel for it therefore requires the explicit
`phiIsZero` declaration. The R1 convergence control is compared at the
vector-potential difference midpoint; this deliberately exposes its scalar-term
time offset rather than assigning a single time to the combined field.

`SpatialDiscretization::Collocated` samples everything at cell centres.
`SpatialDiscretization::Staggered` is supported only for R2 and Standard: scalar potential
and charge at centres, vector potential/current/electric components on their
positive faces, magnetic components on the transverse positive edges.
`LevelContract::positionOffset` reports the extra offset from the cell centre
in cell units. In homogeneous vacuum with \f$\epsilon=\mu=\alpha=1\f$,
[Chew, section 2, Eqs. (11)–(13), and the paragraph after Eq. (18)][chew]
give the Lorenz gauge and the component wave equations used here. Component
positions and staggered differences follow [Ryu et al., Appendix A, Eqs. (19)–(24)][ryu];
the arrays and potential update are shared.

## Operators

For collocated reconstruction, the spatial first difference is
\f$D_cf_i=(f_{i+1}-f_{i-1})/(2h)\f$, with symbol
\f$i\sin(kh)/h\f$ [Trefethen, section 5.1, Eqs. (5.1.8)–(5.1.9)][trefethen]. The Standard wave
Laplacian has symbol \f$-\sum_d K_d^2\f$, where
\f$K_d=2\sin(k_dh_d/2)/h_d\f$. The NonStandard symbol is
\f$-[S_z(K_x^2+K_y^2)+K_z^2]\f$, with
\f$S_z=1-4\mathcal A\sin^2(k_zh_z/2)\f$ and IPPL's coefficient
\f$\mathcal A=\tfrac14[1+0.02/((h_z/h_x)^2+(h_z/h_y)^2)]\f$
[Fallahi, Eqs. (3.17), (3.21)–(3.25)][fallahi].


For the staggered reading, the forward gradient maps centre scalars to faces,
and the forward curl maps face vectors to edges. Backward divergence returns
face vectors to centres; magnetic divergence instead uses forward differences
from edges to vertices. The backward curl returns edge vectors to faces for
the corresponding field equation. These are the staggered differences of
[Ryu et al., Appendix A][ryu].

Their gradient/divergence composition is the Standard Laplacian: in each
direction, direct substitution gives
\f$D^-D^+f_i=(f_{i+1}-2f_i+f_{i-1})/h^2\f$. Cross-direction differences commute
on the periodic uniform grid, so the divergence of the curl and the curl of the
gradient vanish to round-off in both readings. These are deductions from the
staggered difference definitions and the lattice identities in
[Ryu et al., Appendix A][ryu] and [Clemens and Weiland, section 2,
Eqs. (18)–(24)][fit]. The collocated Laplacian differs from the composition
of centred first differences, whereas the staggered composition is exactly the
Standard Laplacian. The residual monitors that check these identities on
evolved data, with their normalization and time slots, are documented in
`opt-in/diagnostics/README.md`.

Centred first differences annihilate checkerboard modes, so derivative-based
checks in the collocated reading do not observe every grid-scale potential mode
[Trefethen, section 5.3, p. 203][trefethen].

For Standard, the symbol of the collocated mismatch is
\f$L_h-D_c\cdot D_c=-\sum_d4\sin^4(k_dh_d/2)/h_d^2\f$.
Its leading smooth-mode value is \f$-\sum_dh_d^2k_d^4/4\f$; hence on a cubic
mesh its magnitude relative to \f$k^2\f$ is \f$(kh)^2/4\f$ along an axis,
\f$(kh)^2/8\f$ on a face diagonal and \f$(kh)^2/12\f$ on the body diagonal.
At the all-axis checkerboard the mismatch magnitude is \f$\sum_d4/h_d^2\f$.
These are deductions by subtraction and Taylor expansion of the symbols above
[Trefethen, section 5.1, Eqs. (5.1.8)–(5.1.9)][trefethen]. For NonStandard,
subtract the same centred-gradient symbol from its stated wave symbol.

Kokkos kernels operate on the field execution/memory space. Evolution and
stencil passes exchange halos through IPPL. Do not capture a host solver
`this` pointer inside a device kernel.

Load histories after selecting the time step, then call
`evaluateInitialFields()`. Before each solve, write the source at the labels
returned by `ChdrSolver`. `solve()` allocates no diagnostic storage; the
residual monitors, the Fourier probe and the field energies are separate
objects and functions (`opt-in/diagnostics/README.md`).

## Smoothing treatments

A smoothing treatment is the permittivity law of O1-VS on the cell faces of
the cells that a dielectric interface cuts. It is a constant of the program,
a tag at the simulation manager or, for a solver without the manager, at the
material owner (`core/material/Smoothing.h`):

```cpp
using chdr::material::Smoothing;
using chdr::material::SmoothingTreatment;

chdr::simulation::ChDRSimulationManager manager(
    box, map, settings, Smoothing<SmoothingTreatment::TwoColor>{});

chdr::material::MaterialOwner owner(
    mesh, layout, map, Smoothing<SmoothingTreatment::Diagonal>{});
```

Without the tag the treatment is `Disabled`. No interface is then looked for,
and every bit of a run is that of the update without a treatment. The other
two treatments evaluate the permittivity between the cell centers. Their map
therefore satisfies `material::PermittivityFunction` in addition to
`material::PermittivitySampler`: it has the call with a cell index, a position
and the mark of every map, and a call with a position alone. Both are callable
on the device and give the same bits at a cell center.
`material::TwoMaterialMap` has both for every geometry with `contains()`.
O1-VS accepts a permittivity of at least one, and with a treatment this holds
for every evaluated position.

A treatment acts on every cut cell of the run, whatever the body is.

| Treatment | Permittivity on the cell faces | Additional work in a solve | Condition |
|---|---|---|---|
| `Disabled` | The harmonic mean of the two cell values on every cell face | None | None |
| `Diagonal` | One coefficient per cell face. At each cell face beside a cut cell the projected permittivity replaces the harmonic mean (`material::projectedPermittivity()`) | None. The three coefficient fields hold other values | None |
| `TwoColor` | The symmetric positive definite matrix \f$M=B^{1/2}SHSB^{1/2}\f$ with a diagonal \f$B\f$. \f$S\f$ and \f$H\f$ hold at most one factor per cut cell. Each factor is a rank-one update of the identity on the six cell faces of that cell. The inverse of \f$M\f$ has the same form and is exact (`material::CoupledAction`) | If the law has a factor on any rank: the coupled terms of the source, with eleven halo exchanges of one field of three components (next section). If its cuts give no factor, \f$B\f$ alone describes the law, no work is added, and `coupled_permittivity` is zero in the run record | An even number of cells on every periodic axis, if a cell outside the margin of the open axes is cut |

Both smoothing treatments look for one interface plane in every cell with a
jump between its point samples (`core/material/InterfaceReconstruction.h`).
A cell with such a plane is a cut cell. A cell whose samples show a jump and
do not fit one plane is flagged and counted, and it keeps the permittivity of
its center. A feature that lies between all samples of a cell is not seen and
cannot be flagged. A cut cell in the three outermost cell layers of an open
axis is treated as uncut. If no cell is cut outside this margin, the effective
treatment is `Disabled`.

With O1-VS a smoothed owner holds its three coefficient fields in the place
of the three fields of the harmonic mean
(`material::MaterialOwner::allocatedBytes()`). `TwoColor` adds the factors
and the list of their cell faces. In the solver its coupled terms need one
work field of three components and one number per listed cell face (next
section).

The treatment selects the matrix of the permittivity. The gauge coefficient
\f$\chi\f$ is a second setting that does not depend on it:
`FormulationParameters::gauge_m` with `GaugeCoefficient::Uniform`, the
default, or `GaugeCoefficient::RaisedForStability`, which stores one more cell
field if a cell is raised. "Time step" below gives the two gauge policies and
the time-step bound of a smoothed law, which can lie below that of the vacuum.
It is the vacuum bound divided by the root of the larger of two numbers, the
scalar bound and the transverse bound. `setSafetyFactor()` refers to the
time-step bound of the selected law. The scalar and the transverse bound are
proved for a periodic box. In a box with a Mur face they describe the
interior, and no proof covers the Mur rows. The run record names the requested
and the effective treatment, the gauge policy, and the scalar and the
transverse bound under `effective.solver`.

Two tests compare the treatments. Each has one geometry and two meshes, so
neither establishes an asymptotic order or a statement for every interface.
`PlateStack.DiagonalIsSecondOrder` has plates normal to a mesh axis whose
sides lie between cell faces, and it measures the largest absolute error of
\f$A_y\f$ over all cells. This error falls with the order two to within 0.1
for `Diagonal` and with an order below 1.5 for `Disabled`.
`PlateStack.TwoColorTilted` has plates that are tilted against the mesh. It
measures the largest absolute error of \f$B_z\f$ at the positions that lie at
least 1/16 of the plate period away from both plate sides, divided by the
largest exact magnitude at these positions. This error falls with an order of
at least 1.7 for `TwoColor` and with an order of at most 1.4 for `Diagonal`
and for `Disabled`. In both tests the treatment under test also has the
smaller error on both meshes. An interface that lies on cell faces cuts no
cell and needs no treatment.

## Effective source with a coupled permittivity matrix

With `Smoothing<SmoothingTreatment::TwoColor>` the owner builds B and the
factors of the coupled matrix (`core/material/CoupledSetup.h`).
If any rank has a factor, `O1VSUpdate` first forms the source for B.
It adds the remaining terms before calling the same Standard recurrence.
`formulation/CoupledEffectiveSource.h` gives the terms of the O1-VS source
that remain after the update with the diagonal B of the factorization.
It forms the differences between the full and the diagonal products on the
positive cell faces that belong to at least one factor. The divergence and
gradient then act on the entire interior. Their values can be nonzero on a
cell face without a factor. A component to which every term contributes zero
keeps its bits.

The three products reuse one field of three components and one double per
active cell face of this rank. The field exchanges its halo eleven times per
step. Each product needs three exchanges for the factors. The two forward
products each need one more before the divergence. Every rank of a coupled
law participates, including a rank without an active cell face.

With no factor on any rank, the update uses B alone. A cut can still change B.
With no cut outside the margin of an open axis, the effective treatment is
`Disabled`. The owner then allocates no smoothing coefficients, and an odd
number of cells on a periodic axis is admitted. With any such cut `TwoColor`
needs an even number on every periodic axis. When `TwoColor` was requested,
`coupled_permittivity` in the run record is one if at least one factor acts
and zero otherwise.

For a coupled law, `ChdrSolver::o1vsOperator()` gives B in `face_m`.
Use `ChdrSolver::coupledAction()` for a product with the full permittivity
matrix or its inverse. A null pointer means that one coefficient per cell
face suffices. The update retains its coefficient views if the owner goes
out of scope. The mesh and layout must outlive the solver.

## Time step

Without a setter call the inherited time step is retained. The checked
safety factor S sets \f$\Delta t=S\Delta t_{\max}\f$, with
\f$\Delta t_{\max}=(\sum h_d^{-2})^{-1/2}\f$ for Standard and
\f$\Delta t_{\max}=h_z\f$ for admissible NonStandard aspect ratios
[Fallahi, Eqs. (3.19), (3.20), (3.24)][fallahi]. Standard accepts
\f$0<S<1\f$; NonStandard accepts \f$0<S\le1\f$. Setters refuse changes after
histories have been loaded or reconstructed; initialize before changing their
time spacing. `admitsTimeStep()` states the same interval for a step that is
given as a time: \f$0<\Delta t<\Delta t_{\max}\f$ of the selected update for
Standard and \f$0<\Delta t\le\Delta t_{\max}\f$ for NonStandard. A caller with
such a step checks it first, as `ChDRSimulationManager` does for its explicit
step. Apart from that, the unchecked entry point is for tests, records and
experiments that set a step at or above the bound on purpose.
`timeStepSelection()` tells whether the present step is the inherited one, a
safety factor or a step from the unchecked entry point, and the run record
writes it beside the bound (`time_step_selection`, `time_step_bound`).

With either smoothing treatment the vacuum time step can be too large.
`O1VSUpdate::maxStableTimeStep()` divides the vacuum bound by
\f$\sqrt{\max(\beta,\beta_T)}\f$. The scalar bound \f$\beta\f$ is the larger of
one and the largest ratio of the cellwise bound of the scalar stiffness to
the gauge coefficient \f$\chi\f$. For a diagonal law `ScalarStiffnessBound`
supplies the numerator and \f$\beta_T\f$ is the larger of one and the largest
reciprocal face permittivity. For a coupled law `CoupledStiffnessBound`
supplies the numerator. `coupledTransverseBound()` bounds the transverse
frequencies by products with the absolute values of the inverse factors.
Both bounds are
deductions from the eigenvalue condition of the leapfrog scheme
[kreiss2002SecondOrderWave, section 2, text after Eq. (2.9), p. 1945] for a
periodic box, written out at that function. They bound the nonzero
eigenvalues only. The constructor evaluates both numbers once over all ranks
and refuses a value that is not positive and finite. If the inherited time
step is at or above the reduced bound, `step()`, `reconstructEB()` and
`markHistoryLoaded()` refuse it until a step is selected. `setSafetyFactor()`
selects a fraction of the reduced bound. An explicit time step of the
simulation manager passes `admitsTimeStep()` first. `setTimeStepUnchecked()`
also ends the refusal, and it does not examine the stability interval.

In a box with a Mur face the cut cells in the three outermost cell layers of
an open axis are treated as uncut. All six cell faces of a cell in the two
outermost layers then keep the harmonic face mean. The two numbers describe
the interior only, and no stability proof covers the Mur rows.
`ChdrSolver::materialLaw()` returns the requested and the effective
treatment, the counts of the cut, the flagged and the margin cells, the
scalar and the transverse bound and the largest local gauge parameter. The
run record writes them (`smoothing_requested`, `smoothing`, `cut_cells`,
`flagged_cells`, `margin_cells`, `scalar_bound`, `transverse_bound`,
`local_alpha_max`, `bound_scope`). It writes the three counts only if a
treatment is requested.

`FormulationParameters::gauge_m` selects the gauge coefficient of O1-VS
(`GaugeCoefficient` in `O1VSOperator.h`). `Uniform`, the default, is
\f$\chi=\alpha\varepsilon^2\f$ in every cell. `RaisedForStability` raises
\f$\chi\f$ of a cell to the cellwise bound of the scalar stiffness where that
bound is larger. This is Chew's coefficient with a parameter \f$\alpha\f$ that
depends on the position [chew2014generalizedgauge, the sentence that contains
Eq. (18)], and `alpha_m` is a lower bound of the local parameter. \f$\beta\f$
is then one up to rounding, so with `Diagonal` the time-step bound is that of
the vacuum. The policy changes the scalar potential and the longitudinal part
of the vector potential. With the gauge condition the vector equation is
Ampere's law for every \f$\chi\f$ [chew2014generalizedgauge, Eqs. (19)–(22)],
so the start must satisfy the gauge condition with the selected coefficient.
A start that is made for the other coefficient leaves a gauge residual that
travels as a scalar wave (deduction in
`tests/core/solver/formulation/test_smoothing_residuals.cpp`). The solver
stores one cell field of \f$\chi^{-1}\f$ for this policy, and only if a cell
needs a raise. Raising the coefficient leaves the transverse limit unchanged.
A cell whose six cell faces have the harmonic mean and belong to no factor
keeps its original coefficient. This includes the two outermost layers of
an open axis. The run
record writes the policy and the largest local parameter
(`gauge_coefficient`, `local_alpha_max`).

No filter is added. NonStandard's axial
Nyquist endpoint is a repeated root; its recorded growth follows the
discrete recurrence (deduction from Eq. (3.24)).

## Tests and evidence

The solver tests are in `demos/chdr/tests/core/solver`. The directories
`support`, `operators`, `accuracy` and `mur` each build an executable named
`test-chdr-solver-<directory>` with `BUILD_TESTING` and `IPPL_ENABLE_UNIT_TESTS`.
The [test index](../../tests/README.md) lists every entry and its source files.
The project Nix configuration also enables CHDR, FEL, FFT and SOLVERS with
SERIAL and OPENMP. Use at most two compiler jobs for local development.

From the IPPL checkout, retain the usual toolchain and dependency options when
configuring. For an existing configured build, enable the relevant modules with:

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DIPPL_ENABLE_UNIT_TESTS=ON \
  -DIPPL_ENABLE_CHDR=ON -DIPPL_ENABLE_FEL=ON \
  -DIPPL_ENABLE_FFT=ON -DIPPL_ENABLE_SOLVERS=ON
cmake --build build --parallel 2 --target test-chdr-solver-support \
  test-chdr-solver-operators test-chdr-solver-accuracy test-chdr-solver-mur \
  test-chdr-formulation
ctest --test-dir build --no-tests=error -R '^chdr\.solver\.' \
  -LE 'long|record' --output-on-failure -j1
ctest --test-dir build --no-tests=error -R '^chdr\.solver\.' \
  -L 'long|record' --output-on-failure -j1
```

The last selection runs the longer ladders and supplementary records separately.
Use `-V` to retain numerical records from passing tests. Python3 and an MPI
launcher are required for complete rank comparisons; unavailable comparisons
appear as skipped tests. The tests of the opt-in diagnostics (`chdr.diagnostics.*`)
and of the programs under `apps/` (`chdr.vacuum.*`, `chdr.interface.*`) are
described in their own READMEs.

The CTests separate bounded unit checks, long ladders and records. Tests run
on one and two MPI ranks with one OpenMP thread per rank. Numerical assertions
use global reductions. Rank fixtures compare global-index owned-cell dumps,
including the source/potential seam cases. The rank-invariance field-statistic
checks (`tests/core/solver/support/OwnedStatistics.h`) use balanced pairwise local sums
before their plain-double MPI sum. This keeps their rounding depth logarithmic
in the cell count; the fixed sum over at most four components adds a bounded
local depth (deduction from [Jeannerod and Rump, p. 7][roundoff]). The evolved
fields are unaffected. Maxima still use MPI_MAX. The same helper serves both
the rank-record writer and the serial-reference comparison. Configure `CHDR_SOLVER_RECORD_ROOT`
to relocate generated records; its default is
`build/demos/chdr/tests/core/solver/runs`. It contains serial and MPI2
subdirectories. CTest assigns each producer's `CHDR_SOLVER_RECORD_DIR`; a direct
executable invocation can set that variable itself. Preserve these directories
with the run log.

| Test suites | Main checks |
|---|---|
| `Manufactured` | Source sign, all components and time labels; wrong-label control |
| `Levels`, `GaugeCancellation`, `LevelEquivalence` | Discrete gauge cancellation, R1 closed form and bitwise R2/R2Prime equivalence |
| `Convergence`, `LongConvergence`, `StaggeredConvergence`, `LongStaggeredConvergence` | Mixed source-free and analytic sourced waves, compared at each output's label |
| `LongGaugeGrowth` | Gauge norm in the first and last of ten periods |
| `Dispersion`, `RecordDispersion` | Single-root cumulative phase and angular dispersion |
| `TimeStep`, `TimeStepLong`, `TimeStepRecords` | Permitted range, effective safety factor, bounded/growing histories and endpoint records |
| `Comoving` | Co-moving mode and bunch-train reconstruction versus exact symbols and leading-order predictions |
| `RankGather`, `RankCases`, `SerialReference`, `StableStatistics` | Owned fields and well-conditioned reductions across rank layouts |
| `ChdrSolverContract` | Construction contract of `ChdrSolver`, and its evolution against IPPL's Standard solver on the vacuum plane wave |
| `Operators`, `CompactOperators`, `BoxSetup` | Difference symbols, periodic halos and geometry |
| `ChdrStaggered` | Staggered difference composition, component positions and the Standard staggered R2 reconstruction |

The NonStandard source-amplitude record contains two host-side symbol predictions.
The manufactured test checks that the update adds its source without averaging;
the smooth sourced-wave record does not test evanescent near-field response.
That application remains a separate experiment.

The `AnisotropicConvergence` suite uses a different wave vector and anisotropic
cells. Its two-rank entries carry the `long` label. The collocated case checks
field/Gauss convergence, discrete identities and rank agreement; the staggered
case checks finiteness and records the orders, identities and rank differences.
The exact inputs and
numerical assertions are defined in `tests/core/solver/accuracy/Convergence.h` and the named test bodies.

The four upstream Maxwell examples remain compile-only. The Standard example's
update, dispersion and rank claims are covered here by `Manufactured`,
`Dispersion` and `RankCases`. The NonStandard convergence example and the two
image demos retain their compile-only registration; this module does not
modify `test/maxwell`.
Whether to convert the shared NonStandard convergence example into an asserted
runtime test remains unresolved (an open decision). The mapping
above records current coverage and does not settle that upstream change.

## Library references

The citation keys used in source comments identify these works:

- `fallahi2020mithra20fullwavesimulation`: Arya Fallahi (2020), [MITHRA 2.0: A Full-Wave Simulation Tool for Free Electron Lasers][fallahi].
- `christlieb2024GaugeConserving`: Andrew J. Christlieb, William A. Sands and Stephen R. White (2025), [A Particle-in-Cell Method for Plasmas with a Generalized Momentum Formulation, Part III: A Family of Gauge Conserving Methods][gauge].
- `kreiss2002SecondOrderWave`: Heinz-Otto Kreiss, N. Anders Petersson and Jacob Yström (2002), [Difference Approximations for the Second Order Wave Equation](https://doi.org/10.1137/S0036142901397435), SIAM J. Numer. Anal. 40, 1940–1967.
- `chew2014generalizedgauge`: Weng Cho Chew (2014), [Vector Potential Electromagnetic Theory with Generalized Gauge for Inhomogeneous Anisotropic Media][chew].
- `ryu2016potentialfdtd`: Christopher J. Ryu, Aiyin Y. Liu, Wei E. I. Sha and Weng Cho Chew (2016), [Finite-Difference Time-Domain Simulation of the Maxwell–Schrödinger System][ryu].
- `trefethen1996FiniteDifferenceSpectral`: Lloyd N. Trefethen (1996), [Finite Difference and Spectral Methods for Ordinary and Partial Differential Equations][trefethen].
- `schneider2010UnderstandingFdtd`: John B. Schneider (2010), [Understanding the Finite-Difference Time-Domain Method][schneider]; equation and printed-page references use the author PDF dated 2026-03-22.
- `clemens2001FiniteIntegration`: Markus Clemens and Thomas Weiland (2001), [Discrete Electromagnetism with the Finite Integration Technique][fit].
- `jeannerod2013ImprovedErrorBounds`: Claude-Pierre Jeannerod and Siegfried M. Rump (2013), [Improved Error Bounds for Inner Products in Floating-Point Arithmetic][roundoff].
- `oskooi2010meep`: Ardavan F. Oskooi et al. (2010), [Meep: A Flexible Free-Software Package for Electromagnetic Simulations by the FDTD Method][meep].
- `jones1988MultiPointImpedance`: Michael G. Jones and Tony L. Parrott (1988), [Evaluation of a Multi-Point Method for Determining Acoustic Impedance](https://ntrs.nasa.gov/citations/19880017529), NASA TM-100637; Analysis, equations (1)–(3), p. 3.
- `heinzel2002SpectrumSpectralDensity`: Gerhard Heinzel, Albrecht Rüdiger and Roland Schilling (2002), [Spectrum and Spectral Density Estimation by the Discrete Fourier Transform (DFT), Including a Comprehensive List of Window Functions and Some New Flat-Top Windows][window].
- `mur1981AbsorbingBoundaryFdtd`: Gerrit Mur (1981), [Absorbing Boundary Conditions for the Finite-Difference Approximation of the Time-Domain Electromagnetic-Field Equations](https://doi.org/10.1109/TEMC.1981.303970).
- `bamberger1987SecondOrderCorner`: Alain Bamberger, Patrick Joly and Jean E. Roberts (1987), [Second Order Absorbing Boundary Conditions for the Wave Equation: A Solution for the Corner Problem](https://inria.hal.science/inria-00075909).
- `fornberg1988FiniteDifferenceFormulas`: Bengt Fornberg (1988), [Generation of Finite Difference Formulas on Arbitrarily Spaced Grids](https://doi.org/10.1090/S0025-5718-1988-0935077-0).
- `trefethen1986OneWayWellPosed`: Lloyd N. Trefethen and Laurence Halpern (1986), [Well-Posedness of One-Way Wave Equations and Absorbing Boundary Conditions](https://doi.org/10.1090/S0025-5718-1986-0856695-2).
- `eymard2000FiniteVolume`: Robert Eymard, Thierry Gallouët and Raphaèle Herbin (2000), [Finite Volume Methods](https://hal.science/hal-02100732), Handbook of Numerical Analysis 7, 713–1020, doi:10.1016/S1570-8659(00)07005-8; page references use the author version hal-02100732v2.
- `saad2003IterativeSparseSystems`: Yousef Saad (2003), [Iterative Methods for Sparse Linear Systems](https://doi.org/10.1137/1.9780898718003), second edition, SIAM; page references use the [author's copy](https://www-users.cse.umn.edu/~saad/books.html).

[fallahi]: https://arxiv.org/abs/2009.13645
[gauge]: https://arxiv.org/abs/2410.18414
[chew]: https://arxiv.org/abs/1406.4780
[ryu]: https://doi.org/10.1109/JMMCT.2016.2605378
[trefethen]: https://people.maths.ox.ac.uk/trefethen/pdetext.html
[schneider]: https://eecs.wsu.edu/~schneidj/ufdtd/
[fit]: https://doi.org/10.2528/PIER00080103
[roundoff]: https://doi.org/10.1137/120894488
[meep]: https://doi.org/10.1016/j.cpc.2009.11.008
[window]: https://hdl.handle.net/11858/00-001M-0000-0013-557A-5
