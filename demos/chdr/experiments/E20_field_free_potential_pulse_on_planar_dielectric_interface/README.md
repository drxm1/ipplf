# E20. Field-free potential pulse at a planar dielectric interface

[E20.typ](E20.typ) specifies the two potential histories and the measurements.
The pulse, mesh, time step and observation targets are those of
[E16](../E16E17_normal_incidence_on_planar_dielectric_interface/E16.typ).

From the project root, in the project Nix environment, build the executable
and check the continuum sampler.

```sh
bash scripts/build-ippl.sh --worktree e20 configure
bash scripts/build-ippl.sh --worktree e20 build --target chdr-experiment-e20 test-e20-reference
bash scripts/build-ippl.sh --worktree e20 test -R '^chdr\.experiments\.e20\.reference$'
```

Set `exe` to the absolute path of `worktrees/e20/build/bin/chdr-experiment-e20`
and `inputs` to the absolute path of this directory's `inputs/`.
Run the five levels from an empty output directory on the workstation with 32 hardware threads.

```sh
export OMP_NUM_THREADS=4 OMP_PLACES=threads OMP_PROC_BIND=spread
for cells in 128 256 512 1024 2048; do
  mpiexec -n 8 --map-by slot:PE=4:HWTCPUS --bind-to hwthread --report-bindings \
    "$exe" --input "$inputs/E20-n$cells.yaml" || exit 1
done
```

Each input writes to `E20-n<cells>/`.
In `measurements.csv`, the squared electric field and squared scalar-potential gradient
give the relative cancellation error of E20.meas01.
The two initial weighted scalar-potential sums give the common denominator of E20.meas02.
The final error and reference sums give the relative scalar-potential error on each side (E20.meas03).
The history includes the three named observations.

`profiles.csv` gives the numerical and continuum line samples at the initial, midpoint and final observations.
All quantities at an observation share the step selected for the reconstructed electric field.
Each row gives the actual time of its own quantity.
`run.json` records the two coefficients, the two continuum fractions, the solver settings and the build.
