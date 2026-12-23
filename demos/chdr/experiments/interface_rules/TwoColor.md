# Periodic IPPL test of the two-color law

Build the target `chdr-two-color` in a ChDR build.
The older single-rank `chdr-interface-compare` program is a separate experiment.
The new program accepts a JSON array of jobs.
Run from the directory relative to which the paths in the job list are given.

```sh
cmake --build "$build" --target chdr-two-color
"$build/bin/chdr-two-color" jobs.json
mpirun -np 2 "$build/bin/chdr-two-color" two-ranks.json
```

A job names a physical input file, a rule and an output prefix.
Give each job a separate prefix. The output directory must exist.
Each process writes one file, with its rank before the .json extension.

```json
[{"case":"pulse.json","method":"symmetric","output":"test","check":10}]
```

* `stock` calls the existing O1-VS solver on the center values.
* `projected` applies the projected diagonal.
* `symmetric` applies the black, white and black rank-one factors on the cell faces.
* `original` uses the same symmetric factors with Chew's original gauge coefficient.
  The other two smoothed cases increase the scalar mass locally where required
  for the scalar stability bound [chew2014generalizedgauge, Eqs. (15) to (18)].

A mesh with no cut cells takes the stock path.
Each axis is periodic with an even number of cells. Each rank owns at least
four planes along x for the setup certificate. The simulation uses one layer.
A split through the interface transfers the three product components of the
participating cell faces. The last exchange supplies the two divergences.
HaloMeasurements.cpp stages device messages on each rank for a host MPI library.
The MPI adapter assumes the Isend, Recv and Waitall sequence of IPPL HaloCells.

In Cases.h the experiment defines a scalar function of physical position.
Only this function, the grid and the local cell range enter makeFactors().
A case file gives the box lengths, shape, source, receivers, duration and
nominal permittivity. The first scalar sample lies at minus half the box length.
A positive electric sample is half a cell from it along its own axis.
The time of record i is (i + 0.5) dt. Add each detector trace over all
rank files after the run. The normalization is already global.
Each rank saves its own elapsed times, maximum live Kokkos view bytes,
outgoing MPI payload and final field fingerprints.

The optional `dt` must be at most 0.99 of the smaller certified step and the
vacuum step [werner2007StableFdtdAnisotropic, Eq. (33)].
The default is that upper value. A positive `check` gives the interval for
constraint measurements. The four maxima are the absolute gauge defect,
the absolute Gauss defect, the weighted divergence of the vector potential
and the charge density. The last two give the scale of the first two.
Use `dump` only for small meshes to inspect the prepared factors and local rows.
