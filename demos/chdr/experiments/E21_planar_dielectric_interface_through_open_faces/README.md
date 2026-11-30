# E21. A planar dielectric interface through four open faces

[E21.typ](E21.typ) defines the two boxes, the pulse and the three measurements.
E21 uses the local material speed in the Mur rows.
E21-M uses the vacuum speed in the same dielectric geometry.
E21-V uses vacuum throughout. Each input selects 8, 12 or 18 cells per pulse half-width.

From the project root, in the project Nix environment, build the executable and check the comparison.

```sh
bash scripts/build-ippl.sh --worktree e21 configure -DBUILD_TESTING=ON
bash scripts/build-ippl.sh --worktree e21 build --target chdr-experiment-e21 test-e21-comparison
bash scripts/build-ippl.sh --worktree e21 test -R '^chdr\.experiments\.e21\.comparison$'
```

Set `exe` to the executable under `worktrees/e21/build/bin/`,
and `inputs` to the absolute path of this directory's `inputs/`.
Run from a directory with space for the output.
Both meshes reside on the same MPI rank. On the 16-core workstation use

```sh
export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=spread
mpiexec -n 1 --map-by slot:PE=16 --bind-to core "$exe" --input "$inputs/E21-n8.yaml"
```

Each input writes to a directory with its own case and mesh level.
Run the two coarser levels first and measure the peak resident memory before starting level 18.
The reference box is released after the last comparison.
E21-n8 continues in the small box to step 100000.

| File | Contents |
|---|---|
| `measurements.csv` | The difference energy and reference energy on each side during the comparison, and the small-box energy on each side throughout the run. After the late observation the long run saves every 16th step. |
| `difference_map.csv` | The largest difference energy density during steps 1 through the last comparison in the first cell layer above the physical plane `z = 0`. The coordinates are cell centers. |
| `run.json` | The mesh and solver settings, observation steps, first nonzero boundary step in the reference box, initial reference energy and peak initial reference energy density. |

The reference energies cover the cells of the small box.
The output contains the energies and densities before normalization.

The three inputs `E21-movie-n18.yaml`, `E21-M-movie-n18.yaml` and `E21-V-movie-n18.yaml` repeat the runs of level 18
with the observation `movie_plane` (E21.typ, "Additional output for a video").
They write the files above and two more.

| File | Contents |
|---|---|
| `movie_plane.bin` | For step 0, every second step and the last compared step: the energy density of the small-box field and then the difference energy density, in the cell layer of `difference_map.csv`. The values are 64-bit floating-point numbers in the byte order of the machine, with `j` as the outer and `i` as the inner index. |
| `movie_frames.csv` | The step index and the R2 field time of each saved step. |

`run.json` records the number of cells along `x` and `y` and the number of saved steps under `effective.movie_plane`.
Without the observation `movie_plane` the executable writes neither file.
