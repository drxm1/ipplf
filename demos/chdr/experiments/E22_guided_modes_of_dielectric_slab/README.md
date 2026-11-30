# E22. Guided modes of a dielectric slab

[E22.typ](E22.typ) defines the six modes, the two potential histories and the measurements.
The four short runs for each mode measure the frequency error and the field residual under mesh refinement.
The million-step runs on the coarsest mesh measure the stability and the decay of the evanescent field.

Build the program and check its continuum reference from the project root.

```sh
direnv exec . bash scripts/build-ippl.sh --worktree e22 configure
direnv exec . bash scripts/build-ippl.sh --worktree e22 build --target chdr-experiment-e22 test-e22-reference
direnv exec . bash scripts/build-ippl.sh --worktree e22 test -R '^chdr\.experiments\.e22\.reference$'
```

In the project environment, set `exe` to the absolute path of the built executable
and `inputs` to the absolute path of this directory's `inputs/`.
Run from an empty output directory.

```sh
export OMP_NUM_THREADS=4 OMP_PLACES=threads OMP_PROC_BIND=spread
for mode in TE0 TE1 TE2 TM0 TM1 TM2; do
  for mesh in n24 n48 n96 n192 long-n24; do
    mpiexec -n 8 --map-by slot:PE=4:HWTCPUS --bind-to hwthread \
      "$exe" --input "$inputs/E22-$mode-$mesh.yaml" || exit 1
  done
done
```

Each input writes to a directory with the same name as the input, without the extension.

| File | Contents |
|---|---|
| `observations.csv` | R2 field time, complex electric and magnetic mode coefficients, numerical and reference energies, and the fitted field residual at each observation. |
| `profile.csv` | One row per cell layer with the sample height relative to the slab center, the mean complex profile and the continuum profile. |
| `run.json` | Mode, frequency, slab and vacuum wavenumbers, mesh, time step, observation schedule and MPI decomposition. |

For the profile, all runs sample every `N_x/8` steps from step zero.
In a long run this is every third step. The observation file records every 64th step.
