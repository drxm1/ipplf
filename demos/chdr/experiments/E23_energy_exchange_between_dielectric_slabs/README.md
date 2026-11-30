# E23. Energy exchange between two dielectric slabs

The E23 executable loads the even and odd continuum modes of two finite slabs
and advances the sum through two exchange periods.
The 24 input files cover the two polarizations on three meshes.
The gap in each input is an integer number of twelfths of the tangential period.
The standalone [specification](E23.pdf) defines the cases and measurements.

Build from the project root.

```sh
direnv exec . bash scripts/build-ippl.sh --worktree e23 configure
direnv exec . bash scripts/build-ippl.sh --worktree e23 build --target chdr-experiment-e23 test-e23-reference
direnv exec . bash scripts/build-ippl.sh --worktree e23 test -R '^chdr\.experiments\.e23\.reference$'
```

Run the executable from an empty output directory with `--input` and the path
to one of the YAML files in `inputs/`.
Each run saves its configuration, geometry, roots and build revision in `run.json`.
The rows of `observations.csv` contain the R2 field time, both complex mode
coefficients and the numerical and reference energies for the whole box,
the positive half and the receiving slab. The positive half contains most of the initial energy.
The regional sums use each component's own staggered position.

Compile the specification from the IPPL checkout with
`typst compile --root demos/chdr --input standalone=true demos/chdr/experiments/E23_energy_exchange_between_dielectric_slabs/E23.typ`.

## Optional spatial field output

For a supplementary N96 run, add `observations.movie_plane.enabled: true`
to a copy of a standard input and use a fresh output directory.
The observer saves the instantaneous native `E_y` for TE or `B_y` for TM
at global storage index `j=0`, with all x samples and every second z layer.

`movie_plane.f32` contains little-endian float32 values in frame, z, x order.
Each plane has 768 rows and 96 columns.
`movie_frames.csv` identifies each frame by its completed step, native R2 time,
exchange-timeline index and carrier-timeline index.
An index of -1 means that the frame is absent from that timeline.
The table also gives the minimum, maximum and sum of squares of the captured
double-precision samples before their conversion to float32.

The exchange timeline has 241 frames across two continuum exchange periods.
The opening timeline has 49 frames across two periods of the mean carrier frequency.
Targets use the nearest native field time, with the loaded state first
and the prescribed final experiment step last in the exchange timeline.
Overlapping steps produce one saved frame.
The `effective.movie_plane` entry in `run.json` records the native component offsets,
sample positions and spacing, timeline definitions and rank intervals.
Its z coordinates are relative to the center of the gap.
The standard diagnostic table is written on the original observation steps.
