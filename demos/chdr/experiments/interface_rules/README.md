# Interface comparison in a periodic box

The executable advances the IPPL potential histories with the staggered R2 reconstruction.
Use one MPI rank on a CPU. The local sparse row numbers refer to the complete mesh.
Do not use this target on a distributed layout or a GPU.

## Run the two examples

Use a CPU build with `IPPL_ENABLE_CHDR=ON`.
Set `build` to the absolute path of that build and run these commands from this directory.
The first Python environment needs NumPy and SciPy.
The second needs Meep, h5py and NumPy.

```sh
cmake --build "$build" --target chdr-interface-compare
program="$build/bin/chdr-interface-compare"
python3 -B compare.py "$program" "$build/receivers" vacuum.json prism.json --rules general plane stock
for body in vacuum prism
do
    OMP_NUM_THREADS=1 "$MEEP_PYTHON" -B against_meep.py "$body.json" \
        "$build/receivers/$body.h5" "$build/receivers/${body}"_*.npz
done
python3 -B check.py "$program" "$build/interface-checks"
```

`compare.py` skips a completed file. Supply `--repeat` after changing an input or rebuilding.
`against_meep.py` reports the largest absolute difference per receiver and divides the largest
of these by the peak over the Meep receivers. It refuses a mismatch in vacuum.
A difference in a dielectric contains the errors of both methods.
`check.py` also exercises nonzero charge, changes of coordinates, a long run near
the vacuum limit and refusal of an inadmissible step.

## Material input

`prepare.prepare(file, epsilon, shape, h, first)` accepts a function of position.
It maps an array of points of shape `(n,3)` to an array of `n` relative permittivities.
`first` is the physical position of scalar sample zero.
Each periodic axis needs at least eight cells of width `h`.
Supply a homogeneous medium or two constant, finite values at least one.
The function must also answer at points between centers.
Point queries alone cannot detect a feature which misses every sampled position.

The default `general` calculation uses the three components everywhere.
The setup fits a plane through each detected crossing.
It counts unreliable tangents and the cells assigned to local means in `flagged_roots`
and `guard_cells`. A detected body without a resolved interior or an insufficient
supply of interior samples stops setup.
The trial step must be below the certified limit.
The binary coefficient table is local to the run and uses native byte order.
Pass only the table prepared for that mesh and material.
The NPZ file contains the receiver arrays and the setup and step measurements in `metadata`.

`stock` runs the existing O1-VS update. `harmonic` assembles the same coefficients
as sparse corrections for the integration check.
`plane` is a comparison with the earlier planar calculation.
It uses the actual intersections of the slab or triangular prism in the examples.
For a cylinder, sphere or ellipsoid this control uses a diagonal approximation.
Its metadata records that choice.
The IPPL update in all three prepared calculations follows Chew's equations
[chew2014generalizedgauge, Eqs. (16) to (18)] and the staggered differences
[ryu2016potentialfdtd, Appendix A]. The test of the native Meep sample locations and
current clock follows [meep136YeeLattice, meep2026StepSrc].

## Test the prediction independently of a pulse

Run these programs in the first Python environment.
They apply the two assembled material maps to analytic fields.
They do not invoke the time integrator.

```sh
python3 -B acceptance.py "$build/acceptance.json"
python3 -B constitutive_check.py "$build/moments.json"
```

For a smooth resolved surface the volume weighted sum of absolute errors
in the displacement fluxes should decrease quadratically with the mesh spacing.
The gap between the two quadratic forms in `constitutive_check.defects`
should decrease cubically. These are predictions for fixed physical fields
with smooth traces on both sides.
See [clemens2001FiniteIntegration, Sec. 1] for the integral equations,
[bauer2011SecondOrderCurvedInterfaces, Sec. 2] for the traces and
[farjadpour2006subpixel, p. 2973] for the continuum perturbation criterion.
The discrete test uses the actual matrix and its inverse.

`acceptance.py` measures both actions for oblique planes and the two forms
for a rotated ellipsoid. It records refused setups as well as computed entries.
`constitutive_check.py` uses a dielectric sphere and also tests the Schur condition
with one group of samples per active cell.
A Rayleigh quotient above one rules out that sufficient matrix inequality.
It does not locate an unstable time step.
The edge cutoffs and the priority for equally distant samples are heuristic.
The latter can change individual entries if two axes are interchanged.

## A time-dependent check with charge

```sh
python3 -B time_test.py "$program" "$build/charged"
python3 -B time_test.py "$program" "$build/charged-refinement" --followup
```

These runs use a smooth periodic level set. The exact electric field has a normal
jump at its zero set. `ExactPulse.h` computes charge and current at their
respective time levels and integrates the electric error against six smooth
weights, three on each side. The output contains one row per step and the
six corresponding unit-pulse reference integrals. The two additional meshes
double the first two resolutions for which setup did not flag an edge.
Keep the setup files with the errors. The smooth-surface estimate assumes
that the heuristic edge rule is inactive.
