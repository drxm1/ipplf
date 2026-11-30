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
