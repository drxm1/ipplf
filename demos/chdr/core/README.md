# ChDR core

The core is the part of the ChDR code that no experiment, test or optional
measurement owns: the shared field container and its sampling contract, the
material description, the discrete operators, the material formulations, the
potential solver, the simulation manager, the source of a moving charge and the
field writer. No file under
`core/` includes a file from `apps/`, `opt-in/`, `tests/` or `testing/`.

Include a core header by its path from `demos/chdr`, for example
`#include "core/solver/ChdrSolver.h"`. The CMake target `chdr-core` is a static
library of `base/FieldContainer.cpp` and `solver/BoxSetup.cpp`; it exports the
`demos/chdr` root as include directory and links `ippl`, `chdr-material` and the
FEL field-container headers. Bare includes such as `#include "ChdrSolver.h"` do
not compile.

| Unit | Headers | Content | Tests |
|---|---|---|---|
| `base/` | `FieldContainer`, `SpatialDimension`, `LevelContract`, `HalfStepOffset`, `Util` | What everything in ChDR shares: the field container of the FEL demo with its ownership check and storage allocation; the spatial dimension; the space and time sampling contract of every field quantity, which the solver defines and the diagnostics, the output and the programs read; the abort helper `chdr::util::abortFailure` | `Levels`, `LevelEquivalence` in `tests/core/solver` |
| `solver/` | `ChdrSolver`, `BoxSetup` | The potential solver over IPPL's Standard and NonStandard FDTD solvers with periodic or Mur faces, and the constructor of a box field container with selectable periodic axes together with the loaders of analytic histories and sources. Its two subdirectories are the solver's own parts | `tests/core/solver` |
| `solver/operators/` | `Operators`, `StaggeredOperators`, `Reconstruction`, `StaggeredReconstruction` | Collocated and staggered differences, and the reconstruction of E and B from the potential histories in each reading | `Operators`, `CompactOperators`, `ChdrStaggered` in `tests/core/solver` |
| `solver/formulation/` | `MaterialFormulation`, `MaterialStepContext`, `HomogeneousUpdate`, `O1VSOperator`, `O1VSUpdate`, `StabilityBounds`, `ScalarStiffnessBound`, `CoupledStiffnessBound`, `CoupledTransverseBound`, `CoupledEffectiveSource` | One O1-VS update with the scalar and transverse stability limits of the selected material law. `GaugeCoefficient` selects the uniform coefficient or a local raise to the scalar majorant. `CoupledEffectiveSource` adds the terms of the coupled matrix beyond those of its diagonal B. `HomogeneousUpdate` uses IPPL's vacuum kernel with a rescaled time step | `tests/core/solver/formulation` |
| `material/` | `MaterialOwner`, `O1VSCoefficients`, `InterfaceGeometry`, `CellReconstruction`, `InterfaceReconstruction`, `ProjectedFaces`, `PlaneFactors`, `CoupledAction`, `CoupledSetup`, `Smoothing`, `PlanarSlab`, `RectangleXZ` | The two material regions `PlanarSlab` and `RectangleXZ`, the cell permittivity and the coefficients on the positive cell faces. `Smoothing<Treatment>` selects the harmonic mean (`Disabled`, the default), a projected permittivity (`Diagonal`) or a symmetric matrix with a local inverse (`TwoColor`). Both smoothing treatments use the same point samples and interface reconstruction. Even for a shifted plane normal to a mesh axis, the two treatments generally differ for the normal field component (`projectedPermittivity()` and `planeMeans()`). When a cut remains outside the open margin, `TwoColor` requires an even number of cells on each periodic axis | `tests/core/material` |
| `simulation/` | `ChDRSimulationManager`, `SimulationConfig` | One lifecycle for a run: box, material map with an optional smoothing treatment, solver settings, stepping with observers and an optional source before every solve | `tests/core/simulation` |
| `source/` | `RigidChargeAlongZ` | The charge and current density of a charge distribution that keeps its shape and moves with constant velocity along z, as cell and face amounts that satisfy the discrete continuity equation of the staggered update. A program supplies the charge of the distribution in boxes of comoving coordinates | `tests/core/source` |
| `output/` | `FieldOutput` | Synchronous owned-cell VTI/PVTI output of fields and material | The output fixture and reader checks in `tests/apps/vacuum-wave` |

Both spatial readings, collocated and staggered, are kept on purpose; they are
two discretizations, not two copies of one. `ChDRSimulationManager` builds its
field container with `solver::makeBoxFieldContainer`, so the box constructor is
the one place that defines mesh and MPI ownership for the runs of the manager;
`chdr-vacuum-wave`, the benchmark of the inherited vacuum update, keeps its own
periodic box and runs IPPL's Standard solver directly. The diagnostics under
`../opt-in/diagnostics` borrow the difference operators and the O1-VS operator
of `solver/operators` and `solver/formulation`; nothing in `core/` depends on them.

[`solver/README.md`](solver/README.md) documents the solver in detail: the
readings and time labels, the homogeneous material, the periodic and Mur faces,
the difference operators, the time step, units, and the solver tests. The
residual monitors, the Fourier probe and the field energies are optional
measurements under [`../opt-in/diagnostics`](../opt-in/diagnostics/README.md).
The programs that use the core are under `../apps`.
