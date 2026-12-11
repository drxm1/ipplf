# E25. A rigid bunch beside a planar dielectric

[E25.typ](E25.typ) defines the bunch, the dielectric, the box with Mur faces along x and y,
the source without its mean along z, the start, the gates and the measurements,
and compares them with the half-space calculation of [`1d/chdr_1d.py`](../../1d/chdr_1d.py).
Each input in [`inputs/`](inputs/) is one run of the table of the runs of E25.typ.
It gives every physical value in SI units: the kinetic energy, the charge, the widths of the
bunch, the permittivity, the gap and the number of cells per meter along x and y.
The case E25-C has no gap, because it measures at the places of all gaps.

From the project root, in the project Nix environment, build the executable and run the checks.

```sh
bash scripts/build-ippl.sh build --target chdr-experiment-e25 test-e25-checks
bash scripts/build-ippl.sh test -R '^chdr\.experiments\.e25\.'
```

`test-e25-checks` checks that every input is valid and has the normalized charge -1,
that the energy surfaces of every measured gap lie inside the box of the input,
that the field probes of a main run lie inside it at the places of E25.typ,
that exactly the five inputs that the run table of E25.typ marks save frames, each in its layer,
that the passes of the four levels have the step counts of E25.typ,
and, in a small box on 2 cells per millimeter, the dielectric cells, the source and the start.
One solve of the vacuum update must keep the start in every cell outside the outermost layers
along x and y.
Two Gauss-Legendre rules must give the same integral of the start on the standard box.
With the dielectric, the gauge residual and the residual of Gauss's law of E25.meas08 must satisfy
\f$\Gamma^{1/2} = -(G^1 - G^0)/h_t\f$ after one solve.

Set `exe` to the executable under the `bin/` folder of the build and `inputs` to the absolute
path of this directory's `inputs/`. Run from a directory with space for the output.
On the 16-core workstation use

```sh
export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=spread
mpiexec -n 1 --map-by slot:PE=16 --bind-to core "$exe" --input "$inputs/E25-a3-p2.yaml"
```

Each input writes to a directory with the same name as the input, without the extension.
A run has 50 passes of M steps. An input can name fewer steps with `run: {steps: N}`;
the run then writes the gates that it completes.
A gated value is that of one passage of the bunch, in SI units.

| File | Contents |
|---|---|
| `energy.csv` | E25.meas01 to E25.meas03: for each gate, gap, frequency \f$f_m\f$ and quantity, the energy per trajectory length and per frequency in J/(m Hz). `dielectric` is the flux into the dielectric, `upward` the flux through the top of the closed surface, `sides` the flux through its two side surfaces, and `work` the energy that the field takes from the bunch. A control run writes the rows of each gap. |
| `probe.csv` | E25.meas04: for each gate, frequency \f$f_m\f$ and component, the amplitude at the probe, the cell in the dielectric with the lower corner (-1, 0, 0) mm. `Ex`, `Ey` and `Ez` are in V s/m, `Hx`, `Hy` and `Hz` in A s/m. `x_mm`, `y_mm` and `z_mm` give the place of each sample. A control run does not write this file and the three files below. |
| `profile_x.csv` | E25.meas05: the columns of `probe.csv` for the cells of the profile along x, from the depth 20 mm to \f$a - 4\sigma_\perp\f$, with the components `Ex`, `Ez` and `Hy`. |
| `profiles_y.bin` | E25.meas06 and E25.meas07: the amplitudes of the 13 profiles along y at the depths 2 to 38 mm, as little-endian 64-bit floating-point numbers in the order `[gate][gap][q][m][component][j][re, im]`, with one gap and the components `Ey`, `Ez` (V s/m), `Hy` and `Hz` (A s/m). A profile holds the cells \f$j = 1, \dots, N_y - 2\f$. |
| `profiles_y_samples.csv` | The place of each sample of `profiles_y.bin` in millimeters, in the order `[q][component][j]`, with the cell index `j` along y. |
| `residuals.csv` | E25.meas08: at step 0 and after every pass, \f$r_\max\f$ and \f$r_2\f$ of the continuity residual (`continuity`, not at step 0), of the gauge residual with the permittivity (`gauge`) and of Gauss's law with the permittivity (`gauss`), in the cells at least two cells from every Mur face. The column `time` is the time of the residual. |
| `run.json` | Case, scales, bunch, steps per pass, last step, the ratio \f$h_t/h_\mathrm{max}\f$, first step and number of steps of each of the four gates (a gate is complete if the last step reaches its last solve), and the largest relative error estimate of the integrals of the start. A run with frames also has the keys of the frames under `effective.video`: the file, the layer and its index, the components, the cell counts, `frame_stride` and `frame_count`, the offset of each component from the cell center in cell widths (`component_offsets`, from the LevelContract), and the mesh coordinates of the bunch center at t = 0 in millimeters (`bunch_center_mesh_mm`), which is the point (a, 0, 0) of E25.typ. |
| `video_xz.bin` | Only the runs `E25-a2-p4`, `E25-a8-p4`, `E25-control-p2` and `E25-control-p4`: \f$B_y\f$ on the cell layer \f$j_0\f$ (\f$0 < y < h_y\f$), as little-endian 32-bit floating-point numbers in the order `[frame][component][k][i]`, in solver units. |
| `video_xy.bin` | Only the run `E25-a8-p2`: \f$B_x\f$ and \f$B_y\f$ on the cell layer \f$k_0\f$ (\f$0 < z < h_z\f$), in the order `[frame][component][j][i]`, otherwise as `video_xz.bin`. |
| `video_frames.csv` | For each frame its index, the step \f$n\f$ and the time of \f$\mathbf B^{n-1/2}\f$ in solver units, the distance in millimeters that light travels. A frame is saved at step 0 and at every multiple of \f$\lfloor M/31\rfloor\f$ steps up to the end of pass 20. |
