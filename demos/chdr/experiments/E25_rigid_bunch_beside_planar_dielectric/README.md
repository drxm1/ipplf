# E25. A rigid bunch beside a planar dielectric

[E25.typ](E25.typ) defines the bunch, the dielectric, the box with Mur faces along x and y,
the source without its mean along z, the start, the gates and the measurements,
and compares them with the half-space calculation of [`1d/chdr_1d.py`](../../1d/chdr_1d.py).
Each input in [`inputs/`](inputs/) is one run of the table of the runs of E25.typ.
It gives every physical value in SI units: the kinetic energy, the charge, the widths of the
bunch, the permittivity, the gap and the number of cells per meter along x and y.
The case E25-C has no gap, because it measures at the places of all gaps.

From the project root, in the project Nix environment, build and run the checks.

```sh
bash scripts/build-ippl.sh build --target test-e25-checks
bash scripts/build-ippl.sh test -R '^chdr\.experiments\.e25\.'
```

`test-e25-checks` checks that every input is valid and has the normalized charge -1,
that the passes of the four levels have the step counts of E25.typ,
and, in a small box on 2 cells per millimeter, the dielectric cells, the source and the start.
One solve of the vacuum update must keep the start in every cell outside the outermost layers
along x and y.
Two Gauss-Legendre rules must give the same integral of the start on the standard box.
