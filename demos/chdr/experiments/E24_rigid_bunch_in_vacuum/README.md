# E24. A rigid bunch in vacuum as ρ and J

[E24.typ](E24.typ) defines the lattice of Gaussian bunches, its source, the continuum reference,
the steady state of the mesh, the two starts and the three measurements.
E24 writes the source as amounts and starts in the steady state of the mesh.
E24-P writes point values and starts in the steady state of the mesh for point values.
E24-C writes amounts and starts from the continuum potentials.
Each input selects 2, 4, 8 or 12 cells per millimeter.

From the project root, in the project Nix environment, build the executable and run its checks.

```sh
bash scripts/build-ippl.sh build --target chdr-experiment-e24 test-e24-reference
bash scripts/build-ippl.sh test -R '^chdr\.experiments\.e24\.'
```

`test-e24-reference` checks on 2 cells per millimeter that the box holds no net charge and
no net current for both sources, that the folded sums equal a direct sum over all signed terms,
that the solver reconstructs the field sums of the steady state of the mesh from its potentials,
that one solve with either source keeps that state, and that the measurements give
`c_F = 1` and `r_C = 0` for the continuum field.

Set `exe` to the executable under `build/ippl-cpu/bin/` and `inputs` to the absolute path of
this directory's `inputs/`. Run from a directory with space for the output.
Each input names its number of ranks, and the executable refuses another number.
On the 16-core workstation use

```sh
export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=spread
for input in E24-p2 E24-p4 E24-p8 E24-p12 E24-P-p4 E24-P-p8 E24-C-p4 E24-C-p8 \
             E24-long-p2 E24-C-long-p2; do
  mpiexec -n 1 --map-by slot:PE=16 --bind-to core "$exe" --input "$inputs/$input.yaml" || exit 1
done
export OMP_NUM_THREADS=4
mpiexec -n 4 --map-by slot:PE=4 --bind-to core "$exe" --input "$inputs/E24-ranks4-p4.yaml"
```

Each input writes to a directory with the same name as the input, without the extension.
A time is the time of the R2 fields after the solve n, `t_{n-1/2}`, except where the table names another one.

| File | Contents |
|---|---|
| `residuals.csv` | E24.meas01 at step 0 and at the observation steps: the continuity residual, the gauge residual and the residual of Gauss's law, each with its own time and the two ratios `r_max` and `r_2`. |
| `plane_modes.csv` | E24.meas02 over all steps: the mean coefficient, its spread and the magnitude of the reference coefficient of each component, `n_y` and line `m`, and of `Ez_mean`. |
| `plane_history.csv` | The coefficients of E24.meas02 at the observation steps. |
| `field_errors.csv` | E24.meas03 at the observation steps: `r_M`, `r_C` and the energy `U`. |
| `run.json` | Case, bunch, lower corner of the box, cutoff and largest integers of the sums, steps per pass, last step, number of observations, smallest denominator of the steady state of the mesh, solver settings and MPI decomposition. |

The short runs observe at step 0 and at `floor(j n_T / 32)` for `j = 1, ..., 32`.
The long runs observe at step 0 and at every 10000th step.

The inputs `E24-p12`, `E24-p8`, `E24-P-p8` and `E24-C-p8` also have the observation `slice`
(E24.typ, "Additional output for a video"). They write two more files.

| File | Contents |
|---|---|
| `slice.bin` | For step 0 and every multiple of the frame stride: the energy densities of the numerical field, of its difference from the steady state of the mesh and of its difference from the continuum field, in the cell layer `j = N_y/2`. The values are 64-bit floating-point numbers, little-endian, in the order `[frame][density][k][i]`. |
| `slice_frames.csv` | The frame, the step and the R2 field time of each saved step. |

`run.json` records the layer, the cell counts, the frame stride, the number of frames and the
largest energy density of the continuum field in the layer at step 0 under `effective.slice`.
E24.typ gives the size of `slice.bin` for each level.
