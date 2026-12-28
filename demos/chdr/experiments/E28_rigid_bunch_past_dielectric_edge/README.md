# E28. A rigid bunch past the edge of a dielectric

[E28.typ](E28.typ) defines the bunch, the dielectric with its edge, the box with Mur faces
on all six sides, the start, the measurements and the Meep run,
and compares the field at the end time T with that of Meep.
Each input file in [`inputs/`](inputs/) is one run of the solver in the table of the runs of
E28.typ: `E28-p2.yaml`, `E28-p4.yaml` and `E28-p6.yaml` for the case E28, and
`E28-large-p2.yaml` for the case E28-L.
p is the number of cells per millimeter along x and y; along z the solver has 2p.
The input gives every physical value in SI units: the kinetic energy (in eV), the charge, the
widths of the bunch, the relative permittivity, the gap and the number of cells per meter
along x and y.
The program selects no smoothing treatment, so the solver evolves the harmonic face
permittivity, and `run.json` names it (`effective.solver.smoothing` is `disabled`).

From the project root, in the project Nix environment, build the executable and run the checks.

```sh
bash scripts/build-ippl.sh build --target chdr-experiment-e28 test-e28-checks
bash scripts/build-ippl.sh test -R '^chdr\.experiments\.e28\.'
```

`test-e28-checks` checks the four input files against the table of the runs and the refusal of
inputs that break a rule of E28.typ.
It checks the window function W of the start, and the integral of its line \f$m = 0\f$ on the
box of E28 at p = 2.
In a small box on 2 cells per millimeter it checks the dielectric cells, the source,
that one solve keeps the start, and the cells of the residuals.
On every level it checks the samples of `snapshot.csv` and the layers of `planes.bin`.
[`tests/README.md`](../../tests/README.md) lists each check.

## Runs of the solver

Set `exe` to `chdr-experiment-e28` under the `bin/` folder of the build and `inputs` to the
absolute path of this directory's `inputs/`. Run from a directory with space for the output.
On the 16-core workstation use

```sh
export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=spread
mpiexec -n 1 --map-by slot:PE=16 --bind-to core "$exe" --input "$inputs/E28-p2.yaml"
```

With more than one rank, the ranks divide the box along z.
`E28-p6.yaml` needs the merlin7 cluster.
Each run writes to a new directory with the name of its input file, without the extension.
A run always ends after the solve M of E28.typ, so an input file names no steps and no
duration.
E and B after the solve M have the time T.
All values in the output files are in the normalized units of the solver, with lengths in mm.

| File | Contents |
|---|---|
| `snapshot.csv` | E28.meas01 and E28.meas02: one row per sample of E28.meas01, with the columns `component` (`Ex`, `Ez`, `By`), `x_mm`, `y_mm`, `z_mm` and `value`. |
| `frames.bin`, `frames.csv` | `frames.bin` holds \f$E_z\f$ and \f$B_y\f$ of the samples of `snapshot.csv` at step 0 and after every solve that is a multiple of 2p, as 32-bit floating-point numbers, little-endian. Each frame holds the array of \f$E_z\f$ and then the array of \f$B_y\f$, each in the order `[i][k]`. The two arrays have different lengths along x; `run.json` gives their shapes and the index of their first value. `frames.csv` has one row per frame with `frame`, `step` and `time`, the time of the fields after that solve. |
| `residuals.csv` | E28.meas03 at step 0, after every solve that is a multiple of 25p and after the solve M, with the columns `step`, `quantity` (`continuity`, `gauge`, `gauss`), `time`, `r_max` and `r_2`. |
| `planes.bin`, `planes.json` | `planes.bin` holds all six components of E and B at T for the cell layers of E28.typ, each component at its own place, as 32-bit floating-point numbers, little-endian, row-major. `planes.json` lists each array with its axes, its shape, its places and the index of its first value in `planes.bin`. |
| `field_T/` | For p = 2 (also E28-L) and p = 4: E and B at T in the whole box, written by `FieldOutput` (`field_T-<M>.pvti`, one `.vti` file per rank and `field_T.pvti.series`), 1.7 GB for `E28-p2` and about 13 GB for `E28-p4`. |
| `run.json` | The run record: the case, the box and its partition, the bunch, \f$\varepsilon_r\f$, the solver settings, T, M and \f$h_t/h_\mathrm{max}\f$. It also gives the period of the start and the largest relative error estimate of its integrals, the shapes of the frames, the residual stride, the path of the whole box and the scales. |

## Meep run

[`run_meep.py`](run_meep.py) runs the same bunch and dielectric in Meep, as E28.typ describes
in "Meep run".
It needs Meep with MPI, NumPy and h5py in one Python environment, and the `mpiexec` of the MPI
library that Meep was built with.
Get both from nixpkgs with the commands below, in the directory that holds the output
directories of the solver runs. Meep brings its own h5py with MPI.

```sh
nix build --impure --out-link meep-env --expr \
  'with (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem};
   python3.withPackages (p: [ p.meep p.numpy ])'
nix build --impure --out-link meep-mpi --expr \
  'with (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem};
   python3.pkgs.meep.passthru.mpi'
```

Set `experiment` to the absolute path of this directory and run from the same directory.
Clear `PYTHONPATH` if another Python environment sets it.

```sh
env -u PYTHONPATH OMP_NUM_THREADS=1 meep-mpi/bin/mpiexec -n 4 meep-env/bin/python3 \
  "$experiment/run_meep.py" --level 4 --output meep E28-p2 E28-p4 E28-p6 E28-large-p2
```

- `--level` is r, the number of cubic cells of Meep per millimeter.
- `--output` is the directory for the files of Meep. The script makes it if necessary and
  replaces files of the same name.
- The other arguments are the output directories of the solver runs (one or more). The
  script reads `run.json` and `snapshot.csv` of each. All runs must have the same bunch, gap,
  relative permittivity and T. The name of each directory is `<input>` in the names of the
  files of Meep, so the names must be different.

Before Meep begins, the script checks the integral of the start field, Gauss's law and
Faraday's law of the start field, the interpolation table of the start field, and the samples
of the runs.
An error on one rank ends all ranks.
On 4 ranks of the workstation, the test level r = 2 takes about 1 min.
Meep needs about 10 GB of memory for r = 4 and about 83 GB for r = 8, which runs on the merlin7
cluster.

| File | Contents |
|---|---|
| `meep_r<r>_<input>.csv` | The rows of `snapshot.csv` of the run `<input>`, with the value of Meep at T in `value`, interpolated linearly between the Yee points. The rows of `By` hold \f$H_y\f$ of Meep, which equals \f$B_y\f$ in the units of the solver. |
| `meep_r<r>_planes.h5` | One group per layer of `planes.bin`, named after the axis and the lower face of the layer, for example `y=0`. Each group holds the six components `Ex`, `Ey`, `Ez`, `Bx`, `By`, `Bz` (\f$H_x\f$, \f$H_y\f$, \f$H_z\f$ of Meep) in the plane of that face as 32-bit floating-point numbers, and their places `x_mm`, `y_mm`, `z_mm`. `get_array` of Meep interpolates the values linearly from the Yee points. The attributes of the file give the time, r, the Courant factor and the description of the values. |
| `meep_r4_field.h5` | For r = 4: the group `box` with the six components in the box of E28, as in `meep_r<r>_planes.h5` (3.4 GB). |

In the h5 files the places along each axis of an array are the cell centers of Meep. They
cover the box and one place beyond each face of the box, in the absorbing layer.
