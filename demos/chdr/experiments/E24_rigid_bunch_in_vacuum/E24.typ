#import "../../docs/manual/preamble.typ": *
#import "@preview/cetz:0.3.4": canvas, draw

// The numbers of this specification. Lengths are in millimeters, and c_vac = 1.
#let gamma-beam = 118.417
#let beta-beam = calc.sqrt(1 - 1 / calc.pow(gamma-beam, 2))
#let sigma-z = 3 // rms length of the bunch along its direction of motion
#let sigma-transverse = 1 // sigma_x = sigma_y
#let beam-distance = 5 // a, the distance of the bunch axis from the plane x = 0
#let box-x = (-24, 24)
#let box-y = (-12, 12)
#let box-z = (-18.75, 18.75)
#let extent(interval) = interval.at(1) - interval.at(0)
#let levels = (2, 4, 8, 12) // p, the number of cells per millimeter
#let safety-factor = 0.99
#let courant = safety-factor / calc.sqrt(3) // S = h_t / h
#let rounded(value, digits: 2) = str(calc.round(value, digits: digits))
#let light-speed = 299792458 // m/s
// The spacing of the frequencies and of the wavenumbers k_y that the periodic box contains.
#let frequency-spacing-ghz = beta-beam * light-speed / (extent(box-z) * 1e-3) / 1e9
#let ky-spacing = 2 * calc.pi / extent(box-y) // 1/mm
#let cell-counts(p) = (box-x, box-y, box-z).map(interval => int(calc.round(extent(interval) * p)))
#let million-cells(p) = rounded(cell-counts(p).product() / 1e6, digits: 2)
// The number of cells per wavelength along z of the frequency line m.
#let cells-per-wavelength(p, m) = extent(box-z) * p / m
// The uniform background density relative to the largest density of the bunch.
#let box-volume = extent(box-x) * extent(box-y) * extent(box-z)
#let background-share = calc.pow(2 * calc.pi, 1.5) * calc.pow(sigma-transverse, 2) * sigma-z / box-volume
// The field of the round bunch outside itself, relative to that of a line of charge, minus one,
// for the frequency line m.
#let width-factor-excess(m) = {
  let wavenumber = 2 * calc.pi * m / extent(box-z)
  calc.exp(calc.pow(wavenumber * sigma-transverse / gamma-beam, 2) / 2) - 1
}
#let highest-line = 12
// Decay length gamma / k_z of the field of the line n_y = 0 at the frequency f_1.
#let decay-length-f1 = gamma-beam * extent(box-z) / (2 * calc.pi)
// The relative difference D_k / (k_z^2 / gamma^2) - 1 of the terms with k_x = k_y = 0 on the
// level p, and the first line m at which D_k is negative (13 if none of the twelve lines).
#let sheet-denominator(p, m) = {
  let h = 1 / p
  let time-step = courant * h
  let kz = 2 * calc.pi * m / extent(box-z)
  let spatial = 2 / h * calc.sin(kz * h / 2 * 1rad)
  let temporal = 2 / time-step * calc.sin(beta-beam * kz * time-step / 2 * 1rad)
  (calc.pow(spatial, 2) - calc.pow(temporal, 2)) / calc.pow(kz / gamma-beam, 2)
}
#let first-negative-sheet-line(p) = range(1, highest-line + 1).find(m => sheet-denominator(p, m) < 0)
// Runs. A pass is the time L_z / beta in which a bunch crosses the box once.
#let passes = 16
#let steps-per-pass(p) = extent(box-z) * p / (beta-beam * courant)
// The first step whose R2 fields have a time of at least the given number of passes.
#let last-step(p) = calc.ceil(passes * steps-per-pass(p) + 0.5)
#let long-steps = 1000000
#let long-stride = 10000
#let observation-count = 32
#let runs = (
  (case: "E24", p: 2, ranks: 1, long: false),
  (case: "E24", p: 4, ranks: 1, long: false),
  (case: "E24", p: 8, ranks: 1, long: false),
  (case: "E24", p: 12, ranks: 1, long: false),
  (case: "E24-P", p: 4, ranks: 1, long: false),
  (case: "E24-P", p: 8, ranks: 1, long: false),
  (case: "E24-C", p: 4, ranks: 1, long: false),
  (case: "E24-C", p: 8, ranks: 1, long: false),
  (case: "E24", p: 2, ranks: 1, long: true),
  (case: "E24-C", p: 2, ranks: 1, long: true),
  (case: "E24", p: 4, ranks: 4, long: false),
)
#let input-name(run) = {
  let kind = if run.long { "-long" } else if run.ranks > 1 { "-ranks" + str(run.ranks) } else { "" }
  run.case + kind + "-p" + str(run.p) + ".yaml"
}
// The runs that also save the slice for a video, and the number of steps between two frames.
#let slice-runs = (("E24", 12), ("E24", 8), ("E24-P", 8), ("E24-C", 8))
#let has-slice(run) = not run.long and run.ranks == 1 and slice-runs.contains((run.case, run.p))
#let frame-stride(p) = int(calc.round(steps-per-pass(p) / 48))
#let frame-count(p) = calc.quo(last-step(p), frame-stride(p)) + 1
#let slice-cells(p) = cell-counts(p).at(0) * cell-counts(p).at(2)
#let slice-gigabytes(p) = frame-count(p) * 3 * slice-cells(p) * 8 / 1e9

// The box to scale. One canvas unit is one millimeter. The grey area is the bunch out to two
// rms widths.
#let sketch-label(body) = text(size: 7.5pt, body)
#let bunch-grey = luma(65%)
#let measurement-plane(low, high) = draw.line(
  (low, 0),
  (high, 0),
  stroke: (paint: black, thickness: 0.6pt, dash: "dashed"),
)
#let x-labels(position) = {
  for (x, label) in ((box-x.at(0), $-24$), (0, $0$), (beam-distance, $a = 5$), (box-x.at(1), $24$)) {
    draw.content((position, x), anchor: "east", sketch-label(label))
  }
}
#let sketch-xz = canvas(length: 1.4mm, {
  import draw: *
  let (low, high) = box-z
  rect((low, box-x.at(0)), (high, box-x.at(1)), stroke: 0.8pt + black)
  measurement-plane(low, high)
  circle((0, beam-distance), radius: (2 * sigma-z, 2 * sigma-transverse), fill: bunch-grey, stroke: none)
  line((7.2, beam-distance), (13.8, beam-distance), stroke: 0.6pt + black, mark: (end: ">", fill: black))
  content((10.5, beam-distance + 2.3), sketch-label[velocity $beta$])
  content((high - 0.9, -1.8), anchor: "east", sketch-label[plane $x = 0$])
  x-labels(low - 1)
  for (z, label) in ((low, $-18.75$), (0, $0$), (high, $18.75$)) {
    content((z, box-x.at(0) - 2.3), sketch-label(label))
  }
  content((0, box-x.at(0) - 5.7), sketch-label[$z$ (mm)])
  content((low - 8, 14), sketch-label[$x$ (mm)])
})
#let sketch-xy = canvas(length: 1.4mm, {
  import draw: *
  let (low, high) = box-y
  rect((low, box-x.at(0)), (high, box-x.at(1)), stroke: 0.8pt + black)
  measurement-plane(low, high)
  circle((0, beam-distance), radius: 2 * sigma-transverse, fill: bunch-grey, stroke: none)
  x-labels(low - 1)
  for (y, label) in ((low, $-12$), (0, $0$), (high, $12$)) {
    content((y, box-x.at(0) - 2.3), sketch-label(label))
  }
  content((0, box-x.at(0) - 5.7), sketch-label[$y$ (mm)])
})

= Experiment E24 detailed specs <experiment-e24>
// 2026-12-01: the user accepted this specification. The same day one independent reviewer
// checked it (private/tasks/EXPERIMENTS-E24/reviews/spec-review-answer.md). Changes after the
// acceptance, all from that review: the field of the sheets is exact for the amounts (expected
// behaviour, start); the gauge residual needs two start values; the reported residual ratios are
// of third order; how the residuals are evaluated at sparse observations; the copies of the
// source; the relation to the one-dimensional reference; the purpose of r_M and s_F; the rank
// run; coordinates, rounding, keys and byte layout of the output.

E24 is the first experiment with a source.
The box is periodic in all three directions.
The source is therefore not one bunch of charge but a lattice of identical bunches that fills all space.
All bunches move through the vacuum with the same constant velocity, and a bunch that leaves the box through one face enters it again through the opposite face.
A uniform background of the opposite charge makes the box neutral.
The charge density $rho$ and the current density $vb(J)$ of this lattice are written to the mesh before every step.
The field of the lattice moves with the bunches and keeps its form.
E24 tests three things.
+ *The source.* The written $rho$ and $vb(J)$ satisfy the continuity equation on the mesh, and Gauss's law and the gauge condition hold during a long run.
+ *The field.* The field on the mesh stays the field of the moving lattice of bunches.
  We measure its error for the frequencies $f_1$ to $f_#highest-line$ and three wavenumbers $k_y$, on the plane where a later experiment has a dielectric interface.
+ *No other field.* The part of the field that does not move with the bunches stays small and does not grow.

E24 has no dielectric and no Mur face.

== Experiment E24 bunch and box <E24-bunch-and-box>
All lengths are in millimeters.
With $c_"vac" = 1$ a time is the distance in millimeters that light travels in it.

=== Bunch
The bunch is a Gaussian charge distribution that moves rigidly along $+z$:
$
  rho_"b" (x, y, z, t) = Q/((2 pi)^(3\/2) sigma_x sigma_y sigma_z)
  exp(-(x - a)^2/(2 sigma_x^2) - y^2/(2 sigma_y^2) - (z - beta t)^2/(2 sigma_z^2)), quad
  vb(J)_"b" = beta thin rho_"b" thin vb(hat(z)).
$ <E24-bunch>

#figure(
  table(
    columns: 3,
    inset: 5pt,
    align: (left, right, left),
    stroke: 0.4pt,
    table.header([Quantity], [Value], [Source]),
    [$gamma$], [#gamma-beam], [Project setup document, section 1 (kinetic energy 60 MeV).],
    [$beta$], [#rounded(beta-beam, digits: 8)], [$beta = sqrt(1 - gamma^(-2))$.],
    [$sigma_z$], [#sigma-z mm], [Project setup document, section 1.],
    [$sigma_x = sigma_y$], [#sigma-transverse mm], [Literature review of the project, "Parameters for this comparison".],
    [$a$], [#beam-distance mm], [Chosen here. The setup document leaves $a$ open.],
    [$Q$], [1], [The equations are linear in $Q$.],
  ),
  caption: [The bunch of E24.],
) <E24-bunch-values>

The axes are those of the one-dimensional reference calculation (`1d/README.md`):
the bunch moves along $+z$ on the line $(x, y) = (a, 0)$.
A later experiment places a dielectric in $x < 0$, with its interface on the plane $x = 0$.
In E24 this plane lies in the vacuum, and the field is measured on it.
The setup document names the direction of motion $x$.

The reference calculation has the same Gaussian distribution along $z$, but all of its charge lies on the line $(x, y) = (a, 0)$.
A mesh cannot hold a line of charge, so the bunch of E24 has the widths $sigma_x$ and $sigma_y$.
For $sigma_x = sigma_y$ the field outside the bunch is the field of the line times $exp(k_z^2 sigma_x^2\/(2 gamma^2))$.
Up to the frequency $f_#highest-line$ of @E24-box this factor exceeds one by about $#rounded(width-factor-excess(highest-line) * 1e4, digits: 2) times 10^(-4)$.

This is a deduction.
The density depends on $z - beta t$, so the wave equation of the scalar potential @fitzpatrick2014ClassicalElectromagnetism[Eq. (1.14)] gives
$(k_x^2 + k_y^2 + k_z^2\/gamma^2) thin hat(phi) = hat(rho)$ for each Fourier component.
The component of a line of charge with the wavenumbers $k_y$ and $k_z$ then decays as $e^(-kappa abs(x - a))$, with $kappa^2 = k_y^2 + k_z^2\/gamma^2$.
The Gaussian along $y$ multiplies it by $e^(-k_y^2 sigma_y^2\/2)$.
The Gaussian along $x$ multiplies it by $e^(kappa^2 sigma_x^2\/2)$ where the density of the bunch is negligible.

=== Box
The box is periodic in all three directions (@E24-box, @E24-box-sketch).

#figure(
  table(
    columns: 4,
    inset: 5pt,
    align: (center, center, right, left),
    stroke: 0.4pt,
    table.header([Direction], [Extent (mm)], [Period (mm)], [The period sets]),
    [$z$],
    [$#box-z.at(0) <= z < #box-z.at(1)$],
    [$L_z = #extent(box-z)$],
    [frequencies $f_m = m thin beta thin c_"vac"\/L_z = m times #rounded(frequency-spacing-ghz) "GHz"$],

    [$y$],
    [$#box-y.at(0) <= y < #box-y.at(1)$],
    [$L_y = #extent(box-y)$],
    [wavenumbers $k_y = 2 pi n\/L_y = n times #rounded(ky-spacing, digits: 3) thin "mm"^(-1)$],

    [$x$],
    [$#box-x.at(0) <= x < #box-x.at(1)$],
    [$L_x = #extent(box-x)$],
    [distance of the copies of the bunch along $x$],
  ),
  caption: [The periodic box of E24. $m$ and $n$ are integers.],
) <E24-box>

#figure(
  grid(columns: 2, column-gutter: 12mm, align: bottom, sketch-xz, sketch-xy),
  caption: [The box of E24 to scale at $t = 0$, in the plane $y = 0$ (left) and in the plane $z = 0$ (right).
    The grey area is the bunch out to two rms widths. The dashed line is the plane $x = 0$ of the field measurement.
    All faces of the box are periodic.],
) <E24-box-sketch>

The axis of the bunch is #beam-distance mm from the plane $x = 0$ and #(box-x.at(1) - beam-distance) mm from the face $x = #box-x.at(1)$ of the box.
Because the box is periodic, the charge is a lattice of bunches.
The nearest copies of the bunch are #extent(box-x) mm away along $x$, #extent(box-y) mm along $y$ and #extent(box-z) mm along $z$.

The bunch returns to its first position after the time $L_z\/beta$.
The source is therefore periodic in time, and the field of the bunch contains only the frequencies $f_m$.
The one-dimensional reference calculation solves one problem for each frequency and each $k_y$.
The box contains the frequencies $f_m$ and the wavenumbers $k_y$ of these problems, but not the problems themselves.
The reference calculation has one line of charge in an unbounded vacuum, and E24 has a lattice of Gaussian bunches that is periodic along $x$.
For $k_y = 0$ the field decays along $x$ with the length $gamma\/k_z$, which is #calc.round(decay-length-f1) mm at $f_1$.
On the plane $x = 0$ the field of this line is therefore mainly the sum of the copies along $x$.

=== Net charge and net current
The electric field has the same values on opposite faces of a periodic box, so its flux out of the box is zero.
By Gauss's law @fitzpatrick2014ClassicalElectromagnetism[Eq. (1.1)] the box then holds no net charge.
A periodic field therefore does not exist for a bunch alone.
In the same way the mean of $curl vb(B)$ over the box is zero, and the Ampère–Maxwell law @fitzpatrick2014ClassicalElectromagnetism[Eq. (1.4)] gives for the means over the box
$
  dv(, t) expval(vb(E)) = -expval(vb(J)).
$ <E24-mean-field>
A net current makes the mean electric field grow without limit.
Both statements are properties of the periodic box, not of the bunch:
the box is an endless lattice of bunches, and it has no wall and no distant region where the field lines can end.
E24 therefore subtracts the mean over the box from the charge density, and nothing else.
With $rho_"L"$ the sum of $rho_"b"$ over all copies of the bunch in the lattice,
$
  rho = rho_"L" - Q/(L_x L_y L_z), quad vb(J) = beta thin rho thin vb(hat(z)).
$ <E24-source>
The subtracted density is #rounded(100 * background-share, digits: 2) % of the largest density of the bunch.

=== Mesh
The cells are cubes of the width $h = 1\/p$ mm, with $p$ cells per millimeter on the levels of @E24-levels.
On every level the planes $x = 0$, $x = a$ and $y = 0$ are planes of cell faces.
With cell indices $(i, j, k)$ that start at zero, the cell $(0, 0, 0)$ has its lower corner at $(#box-x.at(0), #box-y.at(0), #box-z.at(0))$ mm.
The source, the start and the reference use these coordinates.

#figure(
  table(
    columns: 7,
    inset: 5pt,
    align: (right, right, center, right, right, right, right),
    stroke: 0.4pt,
    table.header(
      [$p$],
      [$h$ (mm)],
      [$N_x times N_y times N_z$],
      [Cells ($10^6$)],
      [$sigma_x\/h$],
      [$sigma_z\/h$],
      [Cells per wavelength at $f_2$],
    ),
    ..levels
      .map(p => (
        [#p],
        [#rounded(1 / p, digits: 4)],
        [#cell-counts(p).map(str).join($times$)],
        [#million-cells(p)],
        [#(sigma-transverse * p)],
        [#(sigma-z * p)],
        [#rounded(cells-per-wavelength(p, 2), digits: 1)],
      ))
      .flatten(),
  ),
  caption: [The levels of E24. $f_2 = #rounded(2 * frequency-spacing-ghz) "GHz"$ has the wavelength $L_z\/2$ along $z$.],
) <E24-levels>

== Experiment E24 solver configuration <E24-solver-configuration>
#table(
  columns: (1fr, 3.2fr),
  inset: 6pt,
  align: left + top,
  stroke: 0.5pt,
  [Solver], [O1VS with $alpha = 1$, Standard stencil, staggered placement, R2, periodic in all three directions],
  [Material], [Vacuum: $epsilon_r = 1$ in every cell],
  [Domain], [The box of @E24-box with cubic cells],
  [Levels], [$p = #levels.map(str).join(", ")$ cells per millimeter (@E24-levels)],
  [Time step],
  [$h_t = #safety-factor thin h\/sqrt(3)$, so $S = h_t\/h = #rounded(courant, digits: 4)$.
    The program selects it with `ChdrSolver::setSafetyFactor(0.99)`, as in #link(<experiment-e16s>)[E16-S].],
  [Source], [Written before every step (@E24-source-section)],
  [Start], [Potentials at two time levels (@E24-start)],
)

E24 has three cases. Each comparison differs from E24 in one thing.

#figure(
  table(
    columns: 3,
    inset: 5pt,
    align: left,
    stroke: 0.4pt,
    table.header([Case], [Source], [Start]),
    [E24], [amounts (@E24-amounts)], [steady state of the mesh (@E24-mesh-state)],
    [E24-P], [point values (@E24-point-values)], [steady state of the mesh for this source (@E24-mesh-state)],
    [E24-C], [amounts (@E24-amounts)], [continuum potentials (@E24-reference-potentials)],
  ),
  caption: [The cases of E24.],
) <E24-cases>

== Experiment E24 source <E24-source-section>

=== Places and times
The solver takes the charge density at the cell centers and at the half steps, $rho_bold(i)^(n+1\/2)$,
and the current density on the positive cell faces and at the full steps, $J_(z,bold(i)+1/2 bold(e)_z)^n$ (@sec-O1VS-operators).
The step from $t_n$ to $t_(n+1)$ uses these two values (@sec-O1VS-implementation).
$J_x$ and $J_y$ are zero in E24.

The continuity equation on the mesh states that
$
  C_bold(i)^n = (rho_bold(i)^(n+1\/2) - rho_bold(i)^(n-1\/2))/h_t
  + (J_(z,bold(i)+1/2 bold(e)_z)^n - J_(z,bold(i)-1/2 bold(e)_z)^n)/h
$ <E24-continuity>
is zero in every cell.
Let
$G_bold(i)^n = (phi_bold(i)^(n+1\/2) - phi_bold(i)^(n-1\/2))\/h_t + sum_d (D_d^- A_d^n)_bold(i)$
be the gauge residual.
In the vacuum, the backward divergence of the vector update plus the time difference of the scalar update (@sec-O1VS-implementation) give
$
  G^(n+1) - 2 G^n + G^(n-1) = h_t^2 (L_vb(h)^"Standard" G^n + C^n).
$ <E24-gauge-residual>
The recurrence needs two start values.
The gauge residual therefore stays zero if $C$ is zero and the start has $G^0 = 0$ and $Gamma^(-1\/2) = 0$ (@E24-gauss-relation).
This is the form on the staggered mesh of two statements that are discrete in time only @christlieb2024GaugeConserving[Lemma 3.3, Eq. (38), and Theorem 3.3].
Gauss's law then holds as well @christlieb2024GaugeConserving[Theorem 3.5, Eq. (43)].

=== The source of E24: amounts
E24 writes amounts.
$rho_bold(i)^(n+1\/2)$ is the charge in the cell $bold(i)$ at $t_(n+1\/2)$, divided by the volume of the cell.
$J_(z,bold(i)+1/2 bold(e)_z)^n$ is the charge that crosses the cell face between $t_(n-1\/2)$ and $t_(n+1\/2)$, divided by the area of the face and by $h_t$:
$
  rho_bold(i)^(n+1\/2) = 1/h^3 integral_("cell" bold(i)) rho(vb(x), t_(n+1\/2)) dd(V), quad
  J_(z,bold(i)+1/2 bold(e)_z)^n = 1/(h^2 h_t) integral_(t_(n-1\/2))^(t_(n+1\/2)) integral_("face") J_z dd(x) dd(y) dd(t).
$ <E24-amounts>
With these values $C$ is zero in every cell, because the charge of a cell changes by the charge that crosses its faces @fitzpatrick2014ClassicalElectromagnetism[Eq. (1.8)].

For the Gaussian bunch the integrals are differences of the function
$
  Phi_sigma (u) = 1/2 op("erf")(u/(sqrt(2) sigma)).
$
For the cell with the center $(x_i, y_j, z_k)$ let
$
  w_i^x & = Phi_(sigma_x)(x_i + h\/2 - a) - Phi_(sigma_x)(x_i - h\/2 - a), \
  w_j^y & = Phi_(sigma_y)(y_j + h\/2) - Phi_(sigma_y)(y_j - h\/2).
$
One bunch then contributes
$
  rho_bold(i)^(n+1\/2) & = Q/h^3 thin w_i^x w_j^y
  [Phi_(sigma_z)(z_k + h\/2 - beta t_(n+1\/2)) - Phi_(sigma_z)(z_k - h\/2 - beta t_(n+1\/2))], \
  J_(z,bold(i)+1/2 bold(e)_z)^n & = Q/(h^2 h_t) thin w_i^x w_j^y
  [Phi_(sigma_z)(z_k + h\/2 - beta t_(n-1\/2)) - Phi_(sigma_z)(z_k + h\/2 - beta t_(n+1\/2))].
$ <E24-amounts-gaussian>
The source is the sum of these contributions over all copies of the bunch, minus the background of @E24-source,
which is $Q\/(L_x L_y L_z)$ in $rho$ and $beta thin Q\/(L_x L_y L_z)$ in $J_z$.
The program sums the copies along $z$ whose centers are $beta t - l L_z$ with $l = l_0 - 1, l_0, l_0 + 1$,
where $l_0$ is the integer nearest to $beta t\/L_z$ at the time of the value.
Every other copy lies more than 12 rms widths from every sample, along $x$, $y$ or $z$.
There $op("erf")$ rounds to $plus.minus 1$ in double precision, so the differences of $Phi_sigma$ of such a copy are exactly zero.
The sum is therefore the same as the sum over all copies, and $C$ stays zero up to the rounding error of the remaining terms.

=== The comparison E24-P: point values
E24-P writes point values of @E24-source:
$
  rho_bold(i)^(n+1\/2) = rho(vb(x)_bold(i), t_(n+1\/2)), quad
  J_(z,bold(i)+1/2 bold(e)_z)^n = beta thin rho(vb(x)_bold(i) + h/2 vb(e)_z, t_n).
$ <E24-point-values>
A Taylor expansion about the cell center and $t_n$ gives to the leading order
$
  C = (beta h^2)/24 (1 - beta^2 S^2) thin partial_z^3 rho, quad S = h_t\/h.
$ <E24-point-residual>
With point values $C$ is of second order and not zero (deduction).

The two sources approximate the same density with second order.
Both have the continuum field of the density of @E24-source as their reference.

== Experiment E24 analytic continuum reference <E24-reference>
The reference is the field of the lattice of bunches with its background in the continuum.
It has no closed form. It is an exact sum of plane waves.
The wave vectors of the periodic box are $vb(k) = 2 pi (m_x\/L_x, m_y\/L_y, m_z\/L_z)$ with integers $m_x$, $m_y$ and $m_z$.
With the phase
$
  psi_vb(k) (vb(x), t) = k_x (x - a) + k_y y + k_z (z - beta t)
$ <E24-phase>
the density of @E24-source is
$
  rho = sum_(vb(k) != 0) hat(rho)_vb(k) thin e^(i psi_vb(k)), quad
  hat(rho)_vb(k) = Q/(L_x L_y L_z) exp(-1/2 (k_x^2 sigma_x^2 + k_y^2 sigma_y^2 + k_z^2 sigma_z^2)).
$ <E24-reference-density>
The background removes the term with $vb(k) = 0$.
Every term depends on $z - beta t$, so the wave equations of the potentials @fitzpatrick2014ClassicalElectromagnetism[Eqs. (1.14), (1.15)] give
$
  phi = sum_(vb(k) != 0) hat(phi)_vb(k) thin e^(i psi_vb(k)), quad
  hat(phi)_vb(k) = hat(rho)_vb(k) / (k_x^2 + k_y^2 + k_z^2\/gamma^2), quad
  A_z = beta thin phi, quad A_x = A_y = 0.
$ <E24-reference-potentials>
These potentials satisfy the gauge condition $partial_t phi + div vb(A) = 0$ @fitzpatrick2014ClassicalElectromagnetism[Eq. (1.13)].
The fields are $vb(E) = -grad phi - partial_t vb(A)$ and $vb(B) = curl vb(A)$ @fitzpatrick2014ClassicalElectromagnetism[Eqs. (1.11), (1.12)]:
$
  E_x & = -partial_x phi, quad & E_y & = -partial_y phi, quad & E_z & = -gamma^(-2) thin partial_z phi, \
  B_x & = beta thin partial_y phi, quad & B_y & = -beta thin partial_x phi, quad & B_z & = 0.
$ <E24-reference-fields>
$E_z$ is the difference of the two terms $-partial_z phi$ and $-partial_t A_z$, which cancel up to the factor $gamma^(-2) = #rounded(1e5 / calc.pow(gamma-beam, 2), digits: 2) times 10^(-5)$.
A term with $k_x = k_y = 0$ has the potential $gamma^2 hat(rho)_vb(k)\/k_z^2$, and $E_z$ is its only field.

The sums include every term with $exp(-1/2 sum_d k_d^2 sigma_d^2) >= 10^(-20)$.

== Experiment E24 start <E24-start>
The solver needs $A_z$ at $t_0$ and $t_(-1)$, and $phi$ at $t_(1\/2)$ and $t_(-1\/2)$ (@sec-time-placement).
At $t = 0$ the center of the bunch is at $z = 0$.

=== Start in the steady state of the mesh (E24 and E24-P) <E24-start-mesh>
On the mesh, one term $e^(i psi_vb(k))$ is multiplied by $-K_d^2$ under the second difference along the direction $d$,
and by $-Omega^2$ under the second difference in time, with
$
  K_d = 2/h sin (k_d h)/2, quad Omega = 2/h_t sin (beta k_z h_t)/2.
$ <E24-mesh-symbols>
The update of @sec-O1VS-implementation with $epsilon_r = 1$ therefore maps the following state at the steps $n - 1$ and $n$ to the same state at the step $n + 1$ (deduction):
$
  phi_bold(i)^(n+1\/2) & = sum_(vb(k) != 0) hat(rho)^"s"_vb(k) / D_vb(k) thin e^(i psi_vb(k) (vb(x)_bold(i), thin t_(n+1\/2))), quad
  D_vb(k) = K_x^2 + K_y^2 + K_z^2 - Omega^2, \
  A_(z,bold(i)+1/2 bold(e)_z)^n & = sum_(vb(k) != 0) hat(J)^"s"_vb(k) / D_vb(k) thin e^(i psi_vb(k) (vb(x)_bold(i) + h/2 vb(e)_z, thin t_n)).
$ <E24-mesh-state>
$hat(rho)^"s"_vb(k)$ and $hat(J)^"s"_vb(k)$ are the coefficients of the source that the case writes.
With $op("sinc") u = sin(u)\/u$ they are
$
  "amounts:" quad & hat(rho)^"s"_vb(k) = hat(rho)_vb(k) op("sinc") (k_x h)/2 op("sinc") (k_y h)/2 op("sinc") (k_z h)/2, \
  & hat(J)^"s"_vb(k) = beta thin hat(rho)_vb(k) op("sinc") (k_x h)/2 op("sinc") (k_y h)/2 op("sinc") (beta k_z h_t)/2, \
  "point values:" quad & hat(rho)^"s"_vb(k) = hat(rho)_vb(k), quad hat(J)^"s"_vb(k) = beta thin hat(rho)_vb(k).
$ <E24-source-coefficients>
The factors $op("sinc")$ are the means of $e^(i psi_vb(k))$ over a cell, and over a cell face and one step (@E24-amounts).
The start is the state of @E24-mesh-state for $n = 0$ and $n = -1$.

For the amounts $Omega thin hat(rho)^"s"_vb(k) = K_z thin hat(J)^"s"_vb(k)$, which is the continuity equation of @E24-continuity for one term.
The gauge residual of this start is then zero, and Gauss's law holds on the mesh.
For the point values neither is the case.

The sums contain every term of the continuum reference (the cutoff of @E24-reference), also the terms beyond the largest wavenumber of a level, each evaluated at the sample places.
$D_vb(k)$ is zero only for a wave that the mesh carries by itself with the phase velocity $beta$ along $z$, and a term with a small $D_vb(k)$ is large.

$D_vb(k)$ is negative for many terms.
For the terms with $k_x = k_y = 0$ it is negative from the line $m = #first-negative-sheet-line(2)$ on $p = 2$, from $m = #first-negative-sheet-line(4)$ on $p = 4$,
from $m = #first-negative-sheet-line(8)$ on $p = 8$ and from $m = #first-negative-sheet-line(12)$ on $p = 12$.
The potentials of such a term have the opposite sign of the continuum potentials.
For the amounts its field is nevertheless exact.
With $Omega hat(rho)^"s"_vb(k) = K_z hat(J)^"s"_vb(k)$ and $hat(rho)^"s"_vb(k) = hat(rho)_vb(k) K_z\/k_z$, @E24-field-formula gives for $k_x = k_y = 0$
$
  hat(E)_z^"M" = -i (K_z hat(rho)^"s"_vb(k) - Omega hat(J)^"s"_vb(k)) / (K_z^2 - Omega^2) = -i hat(rho)^"s"_vb(k) / K_z = -i hat(rho)_vb(k) / k_z,
$ <E24-sheet-field>
which is the continuum value of @E24-reference-fields (deduction).
This is Gauss's law along $z$ with the exact charge of each cell.

The program records the term with the smallest $abs(D_vb(k))\/(k_x^2 + k_y^2 + k_z^2\/gamma^2)$ of each level:
the signed value of this ratio and its integers $(m_x, m_y, m_z)$.
$D_vb(k)$ does not change if a wave number changes its sign, so the integers are not negative.
Of several terms with the same value the program takes the first in the order of $m_x$, then $m_y$, then $m_z$.

=== Continuum start (E24-C)
E24-C takes the point values of the continuum potentials of @E24-reference-potentials at the same places and times:
$phi(vb(x)_bold(i), t_(plus.minus 1\/2))$, and $A_z (vb(x)_bold(i) + h/2 vb(e)_z, t)$ for $t = t_0$ and $t = t_(-1)$.
To the leading order its gauge residual at the start is
$
  G^0 = (beta h^2)/24 (1 - beta^2 S^2) thin partial_z^3 phi
$ <E24-continuum-start-residual>
(deduction, the expansion of @E24-point-residual with $phi$ in place of $rho$).

== Experiment E24 measurements <E24-measurements>
After $n$ solves the R2 fields $vb(E)^"num"$ and $vb(B)^"num"$ have the time $t_(n-1\/2)$, and each component has its own place (@sec-spatial-placement).
A reference field is always evaluated at the place and the time of the sample that it is compared with.

=== E24.meas01: Continuity, gauge condition and Gauss's law
At an observation after the solve $n >= 1$ the program evaluates three residuals in every cell:
the continuity residual $C_bold(i)^(n-1)$ of $rho^(n-3\/2)$, $rho^(n-1\/2)$ and $vb(J)^(n-1)$ (@E24-continuity),
the gauge residual $G_bold(i)^n$ (@E24-gauge-residual), and the residual of Gauss's law
$
  Gamma_bold(i)^(n-1\/2) = sum_d (D_d^- E_d^("num", n-1\/2))_bold(i) - rho_bold(i)^(n-1\/2).
$ <E24-gauss-residual>
$rho^(n-3\/2)$ belongs to the solve before, which is not observed.
The program writes it again into a separate field for this evaluation. For $n = 1$ it is the source of @E24-amounts at the step $-1$.
At step 0 the program evaluates $G^0$ and $Gamma^(-1\/2)$ of the start. $C$ does not exist there.

The divergence of @E24-field-formula and the scalar update of @sec-O1VS-implementation give
$
  Gamma^(n-1\/2) = -(G^n - G^(n-1))/h_t
$ <E24-gauss-relation>
after every solve (deduction).
Each residual $R_bold(i)$ is a sum of terms $T_(bold(i),q)$, which are the summands of its difference quotients and the charge density.
With $S_bold(i) = sum_q abs(T_(bold(i),q))$ the two reported numbers are
$
  r_max = (max_bold(i) abs(R_bold(i))) / (max_bold(i) S_bold(i)), quad
  r_2 = sqrt((sum_bold(i) R_bold(i)^2) / (sum_bold(i) S_bold(i)^2)).
$ <E24-residual-metrics>
The program evaluates the residuals with the expressions of the diagnostics in `opt-in/diagnostics/`:
`Monitors::continuity`, `Monitors::gauge` and `GaussDefect` of `MonitorRecords.h`.
Their record `ResidualMetrics` gives $r_max$ as `global_m` and $r_2$ as `l2_m / scaleL2_m`.
The scale $S_bold(i)$ contains the summands of the difference quotients, which are larger than the field by the factor $1\/h$.
A residual of the order $h^q$ therefore gives ratios of the order $h^(q+1)$.

*Purpose:* the three residuals show whether the source and the start are consistent on the mesh.
A value at the level of the rounding error means that the equation holds on the mesh.
A larger value is an error of the source or of the start,
because the update propagates the gauge residual by @E24-gauge-residual and @E24-gauss-relation and adds nothing to it.

=== E24.meas02: Field on the plane $x = 0$ for each frequency and each $k_y$
Let $F$ be one of $E_x$, $B_y$ and $E_z$.
$E_x$ and $B_y$ have a layer of samples on the plane $x = 0$, the samples of the cells with $i = N_x\/2 - 1$.
$E_z$ has none, and we take its layer at $x = h\/2$, the samples of the cells with $i = N_x\/2$.
Let $(y_j^F, z_k^F)$ be the place of the sample of $F$ in this layer that belongs to the cell indices $j$ and $k$.
For the integers $n_y$ and $m$, with $k_y = 2 pi n_y\/L_y$ and $k_z = 2 pi m\/L_z$, and after every solve $n$,
$
  a_F^n (n_y, m) & = 1/(N_y N_z) sum_(j,k) F_(j k)^("num", n-1\/2) thin e^(-i (k_y y_j^F + k_z (z_k^F - beta t_(n-1\/2)))), \
  c_F^n (n_y, m) & = (a_F^n (n_y, m)) / (a_F^("ref", n) (n_y, m)).
$ <E24-plane-coefficient>
$a_F^("ref", n)$ is the same sum over the continuum field of @E24-reference-fields.
The factor $e^(i k_z beta t)$ follows the bunches, so $c_F^n$ does not depend on $n$ for a field that moves with them.
The program evaluates $c_F^n$ after every solve, from $n = 0$ to the last step $n_T$, and reports
$
  macron(c)_F = 1/(n_T + 1) sum_(n=0)^(n_T) c_F^n, quad
  e_F^"amp" = abs(macron(c)_F) - 1, quad e_F^"ph" = arg macron(c)_F, quad
  s_F = max_n abs(c_F^n - macron(c)_F),
$ <E24-plane-errors>
for $n_y = 0, 1, 2$ and $m = 1, ..., #highest-line$.

The part of the field that the charged slices $z = "const"$ make is measured separately.
With the mean of $E_z$ over the cross section,
$
  macron(E)_k^n = 1/(N_x N_y) sum_(i,j) E_(z,(i,j,k)+1/2 bold(e)_z)^("num", n-1\/2), quad
  a_"S"^n (m) = 1/N_z sum_k macron(E)_k^n thin e^(-i k_z (z_k + h\/2 - beta t_(n-1\/2))),
$ <E24-sheet-coefficient>
the coefficient $c_"S"^n (m)$ and the numbers $macron(c)_"S"$, $e_"S"^"amp"$, $e_"S"^"ph"$ and $s_"S"$ follow as above.

*Purpose:* $e_F^"amp"$ and $e_F^"ph"$ are the error of the field at the later dielectric interface, for the frequency $f_m$ and the wavenumber $k_y$.
These are the two numbers that label one problem of the one-dimensional reference calculation.
$E_x$ is the largest component. $E_z$ is the component that is a small difference of two large terms (@E24-reference-fields).
$s_F$ is the variation of the coefficient in time. It shows a part of the field that does not move with the bunches, which the mean $macron(c)_F$ can hide.
$c_"S"$ is the same for the terms with $k_x = k_y = 0$.
Their potentials are $gamma^2$ times the potentials of a charge at rest with the same field.

=== E24.meas03: Field that does not move with the bunches, and total error
The energy of two fields is
$
  U(vb(E), vb(B)) = h^3/2 sum_(bold(i),c)
  (abs(E_(c,bold(i)+bold(delta)_c^E))^2 + abs(B_(c,bold(i)+bold(delta)_c^B))^2).
$ <E24-energy>
The solver stores only potentials.
After the solve $n$ it computes its fields from the potentials of the steps $n - 1$ and $n$ with the differences of @sec-O1VS-operators (@sec-time-placement):
$
  vb(E)^(n-1\/2) = -(vb(A)^n - vb(A)^(n-1))/h_t - grad phi^(n-1\/2), quad
  vb(B)^(n-1\/2) = 1/2 curl (vb(A)^n + vb(A)^(n-1)).
$ <E24-field-formula>
Let $vb(E)^"M"$ and $vb(B)^"M"$ be the fields that @E24-field-formula gives for the potentials of the steady state of the mesh (@E24-mesh-state).
They are a formula evaluated on the mesh, not the result of a run.
Let $vb(E)^"ref"$ and $vb(B)^"ref"$ be the continuum fields of @E24-reference-fields. At an observation after the solve $n$,
$
  r_"M"^n = sqrt(U(vb(E)^"num" - vb(E)^"M", thin vb(B)^"num" - vb(B)^"M") / U(vb(E)^"M", vb(B)^"M")), quad
  r_"C"^n = sqrt(U(vb(E)^"num" - vb(E)^"ref", thin vb(B)^"num" - vb(B)^"ref") / U(vb(E)^"ref", vb(B)^"ref")),
$ <E24-field-residuals>
with all fields at $t_(n-1\/2)$.
E24 and E24-C use the state of @E24-mesh-state for the amounts, and E24-P uses it for the point values.
The program also saves $U^n = U(vb(E)^"num", vb(B)^"num")$.

*Purpose:* $r_"C"$ is the error of the field against the continuum. It is the accuracy of the run.
$r_"M"$ is the distance of the run from the steady state of the mesh.
The steady state is the only solution of the update that moves with the bunches, because no term has $D_vb(k) = 0$.
For a correct program $r_"M"$ therefore contains only a field that does not move with the bunches:
what the start leaves behind, or what the update or the rounding error add.
$r_"M"$ is not an error against the true field, and the analysis never uses it as one.

=== Expected behaviour
#figure(
  table(
    columns: 4,
    inset: 5pt,
    align: left,
    stroke: 0.4pt,
    table.header([], [E24], [E24-P], [E24-C]),
    [$C$], [rounding level], [ratios of third order (@E24-point-residual)], [rounding level],
    [$G$ and $Gamma$], [rounding level], [not zero, nearly constant in time], [not zero from step zero (@E24-continuum-start-residual), not growing],
    [$r_"M"$], [rounding level, no growth], [rounding level, no growth], [not zero, not growing],
    [$r_"C"$ and $e_F$], [second order in the limit, constant in time], [second order in the limit], [second order in the limit for the mean, with a spread $s_F$],
    [$e_"S"$], [rounding level (@E24-sheet-field)], [of order one], [mean near the value of E24, large spread $s_"S"$],
  ),
  caption: [The expected behaviour of the three cases. These are deductions from @E24-gauge-residual, @E24-gauss-relation, @E24-mesh-state, @E24-sheet-field and the two expansions.
    $r_max$ and $r_2$ are ratios to a scale of the order $1\/h$, so a residual of second order gives ratios of third order.],
) <E24-expected>
The second order is an asymptotic statement.
On the levels of E24 many lines are outside the range where it shows, because $D_vb(k)$ differs strongly from its continuum value (@E24-start-mesh).
There the error of a line can be of order one, it can grow from one level to the next, and it need not grow with the frequency.
The analysis reports every line on every level.

== Experiment E24 runs <E24-runs>
A pass is the time $L_z\/beta$ in which a bunch crosses the box once.
It takes $L_z\/(beta h_t)$ steps, which is
#levels.map(p => [#rounded(steps-per-pass(p), digits: 1)]).join(", ") steps on the levels $p = #levels.map(str).join(", ")$.
A run of #passes passes ends at the last step $n_T$, the first step whose R2 fields have a time of at least $#passes L_z\/beta$.
The long runs end at the step $10^6$, which is #calc.round(long-steps / steps-per-pass(2)) passes on $p = 2$.

#figure(
  table(
    columns: 6,
    inset: 5pt,
    align: (left, left, right, right, right, center),
    stroke: 0.4pt,
    table.header([Input], [Case], [$p$], [Ranks], [Last step], [Slice]),
    ..runs
      .map(run => (
        raw(input-name(run)),
        [#run.case],
        [#run.p],
        [#run.ranks],
        if run.long [$10^6$] else [#last-step(run.p)],
        if has-slice(run) [yes] else [],
      ))
      .flatten(),
  ),
  caption: [The runs of E24. "Slice" marks the runs that also save the output for a video.],
) <E24-run-table>

Every run evaluates E24.meas02 after every solve.
It evaluates E24.meas01 and E24.meas03 at step 0 and at the steps $n_j = floor(j n_T\/#observation-count)$ for $j = 1, ..., #observation-count$.
The long runs evaluate them at step 0 and at every #long-stride\th step.

The run `E24-ranks4-p4.yaml` divides the box along $z$ into four parts of #calc.quo(cell-counts(4).at(2), 4) or #(calc.quo(cell-counts(4).at(2), 4) + 1) cell layers on four ranks,
as the field layout of IPPL divides the $#cell-counts(4).at(2)$ layers. `run.json` records the bounds.
The bunches then cross four rank boundaries in every pass, one of them at the periodic face of the box.
The run must give the numbers of `E24-p4.yaml` up to the rounding error.
For every saved quantity the analysis reports the largest difference of the two runs,
divided by the largest magnitude of that quantity in `E24-p4.yaml`.

== Experiment E24 saved output
Each run writes the following files. A time is that of the R2 fields, $t_(n-1\/2)$, except where the table states another one.

#table(
  columns: (1fr, 4fr),
  inset: 6pt,
  align: left + top,
  stroke: 0.5pt,
  [`residuals.csv`],
  [
    E24.meas01. One row per observation and residual, with the columns `step`, `quantity`, `time`, `r_max` and `r_2`.
    `quantity` is `continuity`, `gauge` or `gauss`.
    The time is that of the residual: $t_(n-1)$ for $C^(n-1)$, $t_n$ for $G^n$ and $t_(n-1\/2)$ for $Gamma^(n-1\/2)$.
  ],
  [`plane_modes.csv`],
  [
    E24.meas02. One row per component and line, with the columns `component`, `n_y`, `m`, `c_re`, `c_im`, `spread` and `reference_abs`:
    the component (`Ex`, `By`, `Ez`, or `Ez_mean` for $c_"S"$ with `n_y` = 0), $n_y$, $m$, the real and imaginary part of $macron(c)_F$, $s_F$, and $abs(a_F^("ref", 0))$.
  ],
  [`plane_history.csv`],
  [E24.meas02 at the observations of E24.meas01, with the columns `step`, `time`, `component`, `n_y`, `m`, `c_re` and `c_im` of $c_F^n$.
    The components are those of `plane_modes.csv`, including `Ez_mean`.],
  [`field_errors.csv`],
  [E24.meas03. One row per observation, with the columns `step`, `time`, `r_M`, `r_C` and `U`.],
  [`run.json`],
  [
    The configuration of the run, with the keys of the shared run record: the time step under `effective.solver.time_step`,
    the number of ranks and their bounds under `execution`.
    Under `effective.case` it holds the case, under `effective.bunch` the keys `gamma`, `sigma_x`, `sigma_y`, `sigma_z`, `a` and `charge`,
    and under `effective.passes` the keys `steps_per_pass` and `last_step`.
    Under `effective.start` it holds `smallest_denominator_ratio`, the signed $D_vb(k)\/(k_x^2 + k_y^2 + k_z^2\/gamma^2)$ of the term that the start section names,
    and `smallest_denominator_mode`, its integers $(m_x, m_y, m_z)$.
  ],
)

== Additional output for a video
The runs marked in @E24-run-table also have the observation `slice`.
It saves the cell layer $j_0 = N_y\/2$, whose cell centers have $y = h\/2$.
Each component is taken at its own place in the cell, which is at $y = h\/2$ or $y = h$.
This layer lies next to the plane $y = 0$, which contains the axis of the bunch.
For each cell $bold(i) = (i, j_0, k)$ of the layer the program saves three densities,
$
  u_bold(i) (vb(E), vb(B)) = 1/2 sum_c (abs(E_(c,bold(i)+bold(delta)_c^E))^2 + abs(B_(c,bold(i)+bold(delta)_c^B))^2),
$ <E24-slice-density>
for the numerical field $(vb(E)^"num", vb(B)^"num")$, for the field that does not move with the bunches $(vb(E)^"num" - vb(E)^"M", vb(B)^"num" - vb(B)^"M")$,
and for the error $(vb(E)^"num" - vb(E)^"ref", vb(B)^"num" - vb(B)^"ref")$, with the fields of E24.meas03.
It saves them at step 0 and at every multiple of $s$ up to $n_T$.
$s$ is the integer that is closest to one 48th of a pass, which is #frame-stride(8) on $p = 8$ and #frame-stride(12) on $p = 12$.

#table(
  columns: (1fr, 4fr),
  inset: 6pt,
  align: left + top,
  stroke: 0.5pt,
  [`slice.bin`],
  [
    64-bit floating-point numbers, little-endian, in the order `[frame][density][k][i]`:
    frame by frame from step 0, in each frame the three densities in the order above, and in each density $k$ as the outer and $i$ as the inner index.
  ],
  [`slice_frames.csv`], [One row per saved step with the columns `frame`, `step` and `time`.],
  [`run.json`],
  [
    Under `effective.slice` the keys `file`, `frames_file`, `layer_j` ($j_0$), `cells_x`, `cells_z`, `frame_stride` ($s$), `frame_count`,
    and `peak_reference_energy_density`, the largest $u_bold(i) (vb(E)^"ref", vb(B)^"ref")$ of the layer at step 0.
  ],
)
`slice.bin` has #rounded(slice-gigabytes(12), digits: 1) GB on $p = 12$ and #rounded(slice-gigabytes(8), digits: 1) GB on $p = 8$.
The run `E24-p8.yaml` shows E24 on the same mesh and at the same steps as E24-P and E24-C.
The video shows the three densities of each case divided by `peak_reference_energy_density`, against time,
on logarithmic color scales that do not change during the video.

== Experiment E24 analysis
For each line of E24.meas02 we use the complex error $e_F = abs(macron(c)_F - 1)$, which contains $e_F^"amp"$ and $e_F^"ph"$.
The observed order between two successive levels $p < q$ is $ln(e_F (p)\/e_F (q))\/ln(q\/p)$.
It is not defined if one of the two errors is zero, and the table then says so.

- *Source and the two laws (E24.meas01).* A table with the largest $r_max$ and $r_2$ of each residual over each run, for every case and level, against the expectation of @E24-expected.
- *Field on the plane $x = 0$ (E24.meas02).* For E24 and $n_y = 0$, the errors $e_F$ of $E_x$, $B_y$, $E_z$ and $c_"S"$ against the frequency $f_m$, with one curve per level.
  The same for $n_y = 1, 2$, without $c_"S"$, which has $n_y = 0$ only.
  A table with the observed orders of $e_F$ for each line and each pair of levels.
  The same figure for E24, E24-P and E24-C on $p = 4$ and $p = 8$.
  Each line is marked with $abs(a_F^("ref", 0))$ relative to the largest value of its component, from `plane_modes.csv`.
  The largest $s_F$ of each run.
- *Field that does not move with the bunches, and total error (E24.meas03).* $r_"M"$ and $r_"C"$ against the time in passes, for every run, on logarithmic axes.
  The long runs in a separate figure, with $U^n\/U^0 - 1$.
- *Steady state of the mesh.* A table with `smallest_denominator_ratio` and `smallest_denominator_mode` of each level, from `run.json`.
- *Ranks.* The largest relative difference between `E24-ranks4-p4.yaml` and `E24-p4.yaml` for each saved file.

== What E24 does not test
- E24 has no dielectric and no Mur face. A bunch that leaves the box through a periodic face enters it again through the opposite face.
  No bunch enters from outside or leaves through a Mur face.
- The source is a lattice of bunches with a uniform background, not one bunch in free space.
  The field on the plane $x = 0$ contains the fields of the neighboring bunches, so its errors are those of the lattice.
  For $n_y = 0$ the copies along $x$ dominate this field (@E24-box).
  E24 is therefore not the vacuum part of the comparison with the one-dimensional reference calculation.
- E24 has one $gamma$, one bunch with one set of rms sizes, one distance $a$, the Standard stencil, the production time step and a direction of motion along a mesh axis.
- The charge is a smooth density. Particles and their deposition on the mesh are not tested.
- E24.meas02 covers $n_y <= 2$ and $m <= #highest-line$.
