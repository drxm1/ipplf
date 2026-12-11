#import "../../docs/manual/preamble.typ": *
#import "@preview/cetz:0.3.4": canvas, draw

// The numbers of this specification. Lengths are in millimeters, and c_vac = 1 in the formulas.
#let rounded(value, digits: 2) = str(calc.round(value, digits: digits))
#let light-speed = 299792458 // m/s
#let elementary-charge = 1.602176634e-19 // C
#let kinetic-energy-mev = 60
#let rest-energy-mev = 0.51099895069 // m_e c^2 of scipy.constants, as in chdr_1d.py
#let gamma-beam = 1 + kinetic-energy-mev / rest-energy-mev
#let beta-beam = calc.sqrt(1 - 1 / calc.pow(gamma-beam, 2))
#let epsilon-r = 2.13
#let refractive-index = calc.sqrt(epsilon-r)
#let cherenkov-angle = calc.acos(1 / (refractive-index * beta-beam)).deg()
#let charge-nc = -5
#let sigma-z = 3
#let sigma-perp = 0.5 // sigma_x = sigma_y of the main case
#let sigma-perp-wide = 1 // the bunch-width case
#let gaps = (2, 3, 5, 8) // a, the distance of the bunch axis from the dielectric interface
#let wide-gap = 8
#let length-z = 37.5
#let box-z = (-length-z / 2, length-z / 2)
// Distances from the bunch axis to the Mur faces and half the extent along y, for the two boxes.
// side: the planes y = +-side of the closed flux surface. window: the half-width Y_w of the window along y.
#let box-sizes = (
  standard: (vacuum: 80, dielectric: 88, half-y: 80, side: 76, window: 79),
  large: (vacuum: 160, dielectric: 168, half-y: 160, side: 156, window: 159),
)
#let levels = (2, 4, 6, 8) // p, the number of cells per millimeter along x and y
#let video-levels = (2, 4)
#let safety-factor = 0.99
#let frequency-indices = (1, 2, 3, 4) // m of the measured frequencies f_m
#let probe-depth = 1
#let profile-depth = 20
#let profile-spacing = 3
#let profile-depths = range(2, 39, step: profile-spacing) // depth (3 q - 1) mm of the lower x-faces, q = 1, ..., 13
#let amplitude-depth = 2
#let wait-passes = 10
#let gate-passes = 10
#let gate-count = 4
#let total-passes = wait-passes + gate-passes * gate-count
#let passage-divisor = calc.quo(gate-passes, 2) // Hann window: one passage is 2 / gate-passes of the gated transform
#let frames-per-pass = 31
#let video-passes = 20 // the waiting time and the first gate
#let control-levels = (2, 4, 6) // no control on p = 8, where the bunch radiates on the mesh at no measured frequency
// Derived numbers.
#let pass-length = length-z / beta-beam // L_z / beta in millimeters of light travel
#let pass-ns = length-z * 1e-3 / (beta-beam * light-speed) * 1e9
#let frequency-spacing-ghz = beta-beam * light-speed / (length-z * 1e-3) / 1e9
#let frequency-ghz(m) = m * frequency-spacing-ghz
#let wavenumber-z(m) = 2 * calc.pi * m / length-z
// k_c: the largest |k_y| of a transmitted wave that propagates; also k_x of the wave with k_y = 0.
#let transmitted-cutoff(m) = wavenumber-z(m) * calc.sqrt(epsilon-r * calc.pow(beta-beam, 2) - 1)
// The spacing s_m = Delta q_m * 3 mm of the depths in the fit of k_x: the multiple of the profile spacing closest to a quarter wavelength along x.
#let fit-steps(m) = calc.max(1, int(calc.round(calc.pi / (2 * transmitted-cutoff(m)) / profile-spacing)))
#let fit-spacing(m) = fit-steps(m) * profile-spacing
#let highest-source-index = int(calc.floor(calc.sqrt(2 * calc.ln(1e20)) / sigma-z * length-z / (2 * calc.pi)))
#let h-x(p) = 1 / p
#let h-z(p) = 1 / (2 * p)
#let stability-bound(p) = h-x(p) / calc.sqrt(6) // (h_x^-2 + h_y^-2 + h_z^-2)^(-1/2)
#let steps-per-pass(p) = int(calc.ceil(pass-length / (safety-factor * stability-bound(p))))
#let time-step(p) = pass-length / steps-per-pass(p)
#let effective-safety(p) = time-step(p) / stability-bound(p)
#let courant-z(p) = time-step(p) / h-z(p)
#let last-step(p) = total-passes * steps-per-pass(p)
#let frame-stride(p) = calc.quo(steps-per-pass(p), frames-per-pass)
#let cell-counts(p, size) = {
  let box = box-sizes.at(size)
  (int((box.vacuum + box.dielectric) * p), int(2 * box.half-y * p), int(length-z * 2 * p))
}
#let million-cells(p, size) = rounded(cell-counts(p, size).product() / 1e6, digits: 1)
#let cells-per-wavelength(p, m) = length-z / m / h-z(p)
// 1/kappa at k_y = 0, gamma v / (2 pi f_m) (leastEvanescentLength of chdr_1d.py).
#let evanescent-length(m) = gamma-beam * length-z / (2 * calc.pi * m)
// The shortest transverse wavelength of a vacuum wave that stays within the frequency resolution of a gate.
#let in-gate-wavelength(m) = calc.sqrt(calc.pi * gate-passes * pass-length / wavenumber-z(m))
// True if the mesh carries a vacuum wave with the wavenumber k_z of f_m that is slower than
// beta along z, so that the bunch radiates on the mesh at f_m (deduction in the start section).
#let radiation-band(p, m) = {
  let kz = wavenumber-z(m)
  let spatial = 2 / h-z(p) * calc.sin(kz * h-z(p) / 2 * 1rad)
  let temporal = 2 / time-step(p) * calc.sin(beta-beam * kz * time-step(p) / 2 * 1rad)
  temporal > spatial
}
#let band-frequencies(p) = frequency-indices.filter(m => radiation-band(p, m))
// erfc by Simpson's rule, for the share of the bunch charge in x < 0.
#let erfc(x) = {
  let n = 400
  let step = 8 / n
  let total = 0.0
  for k in range(n + 1) {
    let t = x + k * step
    let weight = if k == 0 or k == n { 1 } else if calc.rem(k, 2) == 1 { 4 } else { 2 }
    total += weight * calc.exp(-t * t)
  }
  2 / calc.sqrt(calc.pi) * total * step / 3
}
#let dielectric-share(a, sigma) = erfc(a / (calc.sqrt(2) * sigma)) / 2
#let width-factor-excess(m, sigma) = {
  let kz = wavenumber-z(m)
  calc.exp(calc.pow(kz * sigma / gamma-beam, 2)) - 1
}
// Runs.
#let finest-level-gaps = (3, 8) // the gaps of the main case on the finest level
#let gaps-of-level(p) = if p == levels.last() { finest-level-gaps } else { gaps }
#let main-runs = levels.map(p => gaps-of-level(p).map(a => (case: "E25", gap: a, p: p, size: "standard", sigma: sigma-perp))).flatten()
// A control run (gap: none) measures at the places of each gap in gaps.
#let control-runs = control-levels.map(p => (case: "E25-C", gap: none, gaps: gaps, p: p, size: "standard", sigma: sigma-perp))
#let other-runs = (
  (case: "E25-L", gap: 2, p: 2, size: "large", sigma: sigma-perp),
  (case: "E25-L", gap: 8, p: 2, size: "large", sigma: sigma-perp),
  (case: "E25-W", gap: wide-gap, p: 2, size: "standard", sigma: sigma-perp-wide),
)
#let runs = main-runs + control-runs + other-runs
#let input-name(run) = {
  let gap = if run.gap == none { "-control" } else { "-a" + str(run.gap) }
  let kind = if run.size == "large" { "-large" } else if run.sigma != sigma-perp { "-wide" } else { "" }
  "E25" + kind + gap + "-p" + str(run.p) + ".yaml"
}
#let video-runs = (
  (case: "E25", gap: 2, p: 4, planes: "y"),
  (case: "E25", gap: 8, p: 4, planes: "y"),
  (case: "E25-C", gap: none, p: 2, planes: "y"),
  (case: "E25-C", gap: none, p: 4, planes: "y"),
  (case: "E25", gap: 8, p: 2, planes: "z"),
)
#let video-mark(run) = {
  let found = video-runs.filter(v => v.case == run.case and v.gap == run.gap and v.p == run.p and run.size == "standard" and run.sigma == sigma-perp)
  if found.len() == 0 { "" } else { "plane " + found.map(v => v.planes).join(", ") }
}
#let frame-count(p) = calc.quo(video-passes * steps-per-pass(p), frame-stride(p)) + 1
#let video-gigabytes(p, plane) = {
  let (nx, ny, nz) = cell-counts(p, "standard")
  let (cells, components) = if plane == "y" { (nx * nz, 1) } else { (nx * ny, 2) }
  frame-count(p) * cells * components * 4 / 1e9
}

// Sketches. One canvas unit is one millimeter. The example has the gap a = 5 mm.
#let example-gap = 5
#let sketch-label(body) = text(size: 7pt, body)
#let dielectric-grey = luma(88%)
#let bunch-grey = luma(55%)
#let mur-red = rgb("a33a2a")
#let flux-blue = rgb("1f5a8a")
#let flux-stroke = (paint: flux-blue, thickness: 1.1pt, dash: "dashed")
#let video-stroke = (paint: rgb("3f7f3f"), thickness: 0.7pt, dash: "dash-dotted")
// Plane z = 0, horizontal axis y, vertical axis x. The whole box to scale.
#let sketch-xy = canvas(length: 0.34mm, {
  import draw: *
  let box = box-sizes.standard
  let (x-low, x-high) = (example-gap - box.dielectric, example-gap + box.vacuum)
  let (y-low, y-high) = (-box.half-y, box.half-y)
  rect((y-low, x-low), (y-high, 0), fill: dielectric-grey, stroke: none)
  for depth in profile-depths {
    line((y-low + 4, -depth), (y-high - 4, -depth), stroke: 0.25pt + luma(40%))
  }
  for a in gaps.filter(a => a != example-gap) {
    line((y-low, example-gap - a), (y-high, example-gap - a), stroke: (paint: black, thickness: 0.4pt, dash: "dotted"))
  }
  line((y-low, 0), (y-high, 0), stroke: 0.8pt + black)
  rect((-box.side, 0), (box.side, example-gap + 8 * sigma-perp), stroke: flux-stroke)
  line((0, x-low), (0, x-high), stroke: video-stroke)
  circle((0, example-gap), radius: 2.5, fill: black, stroke: none)
  rect((y-low, x-low), (y-high, x-high), stroke: 1.4pt + mur-red)
  content((0, x-high + 7), sketch-label[Mur face $x = a + #box.vacuum$])
  content((0, x-low - 7), sketch-label[Mur face $x = a - #box.dielectric$])
  content((y-high + 4, 55), anchor: "west", sketch-label[Mur face \ $y = #box.half-y$])
  content((14, example-gap + 7), anchor: "west", sketch-label[bunch])
  content((y-high + 4, -20), anchor: "west", sketch-label[profiles along $y$, \ depths #profile-depths.first() to #profile-depths.last() mm])
  content((y-high + 4, 12), anchor: "west", text(fill: flux-blue, sketch-label[closed flux \ surface]))
  content((y-low + 3, -60), anchor: "west", sketch-label[dielectric])
  content((y-low + 3, 50), anchor: "west", sketch-label[vacuum])
  content((y-low - 3, 0), anchor: "east", sketch-label[$x = 0$])
  content((0, x-low - 17), sketch-label[$y$ (mm)])
})
// Plane y = 0, horizontal axis z, vertical axis x. A part of the box near the bunch, to scale.
#let detail-x = (-24, 14)
#let sketch-xz = canvas(length: 1.5mm, {
  import draw: *
  let (z-low, z-high) = box-z
  let (x-low, x-high) = detail-x
  rect((z-low, x-low), (z-high, 0), fill: dielectric-grey, stroke: none)
  rect((z-low, example-gap - 8 * sigma-perp), (z-high, example-gap + 8 * sigma-perp), fill: luma(96%), stroke: (paint: black, thickness: 0.5pt, dash: "dotted"))
  circle((0, example-gap), radius: (2 * sigma-z, 2 * sigma-perp), fill: bunch-grey, stroke: none)
  line((7, example-gap), (12.5, example-gap), stroke: 0.6pt + black, mark: (end: ">", fill: black))
  content((9.75, example-gap + 1.4), sketch-label[velocity $beta$])
  line((z-low, 0), (z-high, 0), stroke: 0.8pt + black)
  line((z-low, 0), (z-high, 0), stroke: flux-stroke)
  line((z-low, example-gap + 8 * sigma-perp), (z-high, example-gap + 8 * sigma-perp), stroke: flux-stroke)
  line((0.4, -profile-depth), (0.4, example-gap - 4 * sigma-perp), stroke: 1.6pt + luma(45%))
  circle((0.4, -probe-depth), radius: 0.45, fill: black, stroke: none)
  for (z, side) in ((z-low, "west"), (z-high, "east")) {
    line((z, x-low), (z, x-high), stroke: (paint: black, thickness: 1pt, dash: "densely-dashed"))
  }
  content((z-low + 0.5, x-high - 1.2), anchor: "west", sketch-label[periodic])
  content((z-high - 0.5, x-high - 1.2), anchor: "east", sketch-label[periodic])
  content((1.4, -probe-depth - 1.2), anchor: "west", sketch-label[probe])
  content((1.4, -12), anchor: "west", sketch-label[profile along $x$])
  content((z-low + 0.5, example-gap - 8 * sigma-perp + 1), anchor: "west", sketch-label[region of the work])
  content((z-low + 0.5, 1.3), anchor: "west", text(fill: flux-blue, sketch-label[$S_"D"$]))
  content((z-high - 0.5, example-gap + 8 * sigma-perp + 1.3), anchor: "east", text(fill: flux-blue, sketch-label[$S_"U"$]))
  content((z-low - 1, 0), anchor: "east", sketch-label[$0$])
  content((z-low - 1, example-gap), anchor: "east", sketch-label[$a$])
  content((z-low - 1, -profile-depth), anchor: "east", sketch-label[$-20$])
  for (z, label) in ((z-low, $-18.75$), (0, $0$), (z-high, $18.75$)) {
    content((z, x-low - 1.6), sketch-label(label))
  }
  content((0, x-low - 3.8), sketch-label[$z$ (mm)])
  content((z-low - 1, x-high), anchor: "east", sketch-label[$x$ (mm)])
})

= Experiment E25 detailed specs <experiment-e25>

E25 is the first experiment with a source beside a dielectric.
A rigid Gaussian bunch moves through the vacuum on a straight track, parallel to the planar interface of a dielectric.
The bunch radiates into the dielectric. This is Cherenkov diffraction radiation.
The reference is the half-space calculation of `1d/chdr_1d.py` (`1d/README.md`):
one electron on a straight track at the distance $a$ from the planar interface of a lossless dielectric half-space.
E25 compares the solver with this reference in five things.
+ *Spectrum.* The energy that crosses the dielectric interface per trajectory length and per frequency, and the work that the field does on the bunch.
+ *Field.* The complex field, with its phase, at a point and along $x$ through the dielectric interface.
+ *Gap.* How the energy changes with the gap $a$.
+ *Polarization.* The amplitude of each transmitted plane wave, separated into its TE and TM parts.
+ *Angle.* The angle between the wave vector of the transmitted waves and the track.
The project setup document names the radiation, its dependence on the gap, the spectrum, the polarization and the internal Cherenkov angle as the tests of a flat slab (section 2).
The implementation plan adds the complex field with its phase, and a control of the radiation in the vacuum ("Moving electron and planar ChDR").
For each of the five, E25 shows how the error changes over four mesh levels and where the mesh fails.

The comparison uses the frequencies $f_1$ to $f_4$, which are 8, 16, 24 and 32 GHz to within 0.1 %.
A control run without the dielectric shows the radiation that the mesh makes by itself.
E25 uses the Standard stencil.

== Experiment E25 bunch, dielectric and box <E25-setup>
E25 gives every physical value in SI units.
The program converts them with `UnitSystem` (@units-si-input-energy) with the scales $L_0 = 1$ mm and $rho_0 = abs(Q)\/L_0^3$.
In the normalized units of the solver a length is then in millimeters, a time is the distance in millimeters that light travels in it,
and the charge of the bunch is $-1$, so that the values on the mesh have the size of those of E24 (@E24-bunch-values).
The formulas are in these units, except where $c_"vac"$ appears.

=== Bunch
The bunch is the Gaussian charge distribution of E24 (@E24-bunch) with its center on the track $(x, y) = (a, 0)$:
$
  rho_"b" (x, y, z, t) = Q/((2 pi)^(3\/2) sigma_perp^2 sigma_z)
  exp(-(x - a)^2/(2 sigma_perp^2) - y^2/(2 sigma_perp^2) - (z - beta t)^2/(2 sigma_z^2)), quad
  vb(J)_"b" = beta thin rho_"b" thin vb(e)_z.
$ <E25-bunch>

#figure(
  table(
    columns: 3,
    inset: 5pt,
    align: (left, right, left),
    stroke: 0.4pt,
    table.header([Quantity], [Value], [Origin]),
    [$gamma$],
    [#rounded(gamma-beam, digits: 5)],
    [$1 + E_"kin"\/(m_e c_"vac"^2)$ with $E_"kin" = #kinetic-energy-mev$ MeV (project setup document, section 1) and $m_e c_"vac"^2$ of `scipy.constants`, as in `chdr_1d.py`.],
    [$beta$], [#rounded(beta-beam, digits: 8)], [$beta = sqrt(1 - gamma^(-2))$.],
    [$Q$], [#charge-nc nC], [Project setup document, section 1, with the sign of electrons as in `chdr_1d.py`.],
    [$sigma_z$], [#sigma-z mm], [Project setup document, section 1.],
    [$sigma_perp = sigma_x = sigma_y$], [#sigma-perp mm], [Chosen together with the gaps, so that $a >= 4 sigma_perp$.],
    [$a$], [#gaps.map(str).join(", ") mm], [Chosen. No document fixes the gap.],
  ),
  caption: [The bunch of E25.],
) <E25-bunch-values>

The reference has the same Gaussian distribution along $z$, but all its charge lies on the line $(x, y) = (a, 0)$.
For a round bunch the field outside the bunch is the field of this line charge times $exp(k_z^2 sigma_perp^2\/(2 gamma^2))$ (deduction in @E24-bunch-and-box).
With the arrival times of `1d/README.md`, "Equations and normalization", the complex field of the bunch at the frequency $f$ is therefore that of one electron times the bunch factor
$
  b(f) = N_"e" thin exp(-1/2 ((2 pi f sigma_z)/v)^2) thin exp(1/2 ((2 pi f sigma_perp)/(gamma v))^2), quad v = beta c_"vac",
$ <E25-bunch-factor>
and an energy is that of one electron times $b(f)^2$.
$N_"e"$ is the number of electrons, $Q$ divided by the charge of one electron (`electron_count` of `parameters.json`).
`probe_fields.csv` of `chdr_1d.py` contains the first two factors in its columns `_mean_bunch`.
At $f_4$ the last factor exceeds one by #rounded(width-factor-excess(4, sigma-perp) * 1e5, digits: 2) $times 10^(-5)$ in the energy.

The factor holds if the bunch lies in the vacuum.
A share $1/2 op("erfc")(a\/(sqrt(2) sigma_perp))$ of the charge lies in $x < 0$.
This share is #rounded(dielectric-share(2, sigma-perp) * 1e5, digits: 1) $times 10^(-5)$ at $a = 2$ mm and #rounded(dielectric-share(3, sigma-perp) * 1e9, digits: 1) $times 10^(-9)$ at $a = 3$ mm.
E25 accepts this approximation of the reference.

=== Dielectric
The dielectric fills $x < 0$ with $epsilon_r = #epsilon-r$, so that the refractive index is $sqrt(epsilon_r) = #rounded(refractive-index, digits: 4)$.
It has no loss, and its permittivity does not depend on the frequency, as in the reference.
The interface $x = 0$ lies on a plane of cell faces on every level.
For every frequency $sqrt(epsilon_r) beta > 1$, and the transmitted waves with $abs(k_y) < k_"c"$ propagate, with
$
  k_"c" = k_z sqrt(epsilon_r beta^2 - 1), quad k_z = (2 pi f)/v.
$ <E25-cutoff>
This is the bound of the integral in `spectralRadiation` of `chdr_1d.py`.
In the continuum every transmitted wave that propagates has $abs(vb(k)) = sqrt(epsilon_r) beta k_z$ and the component $k_z$ along the track.
The angle $theta$ between its wave vector and the track therefore has $cos theta = 1\/(sqrt(epsilon_r) beta)$ for every $k_y$.
This is the Cherenkov angle $theta_"c" = #rounded(cherenkov-angle, digits: 3)$ degrees (`internal_cherenkov_angle_deg` of `parameters.json`).

=== Box
E25 uses the coordinates of the reference: the dielectric interface is the plane $x = 0$ and the track is the line $(x, y) = (a, 0)$.
The mesh is fixed relative to the bunch. The box therefore moves with $a$ in these coordinates (@E25-box).

#figure(
  table(
    columns: 4,
    inset: 5pt,
    align: (center, left, left, left),
    stroke: 0.4pt,
    table.header([Direction], [Faces of the box], [Extent], [The faces of the box set]),
    [$z$],
    [periodic],
    [$#box-z.at(0) <= z < #box-z.at(1)$ mm, $L_z = #length-z$ mm],
    [the frequencies $f_m = m thin v\/L_z = m times #rounded(frequency-spacing-ghz, digits: 3)$ GHz],

    [$y$], [Mur], [$abs(y) <= #box-sizes.standard.half-y$ mm (large box: #box-sizes.large.half-y mm)], [one bunch, open along $y$],
    [$x$],
    [Mur],
    [$a - #box-sizes.standard.dielectric <= x <= a + #box-sizes.standard.vacuum$ mm \ (large box: $a - #box-sizes.large.dielectric$ to $a + #box-sizes.large.vacuum$ mm)],
    [open above the bunch and below the dielectric],
  ),
  caption: [The box of E25. $m$ is an integer.],
) <E25-box>

#figure(
  grid(columns: 2, column-gutter: 10mm, align: bottom, sketch-xy, sketch-xz),
  caption: [The box of E25 in true proportions for $a = #example-gap$ mm.
    Left: the whole box in the plane $z = 0$. The dotted lines are the dielectric interface for the other gaps, at the same distance from the bunch.
    The thin lines are the profiles along $y$ of E25.meas06 and E25.meas07.
    The dash-dotted line is the layer $j_0$ of the videos. The whole left figure is the layer $k_0$ of the videos.
    Right: a part of the plane $y = 0$ near the bunch. The grey ellipse is the bunch out to two rms widths, and the dotted rectangle is the set $cal(W)$ of the work (E25.meas03).
    The blue dashed lines are the bottom $S_"D"$ and the top $S_"U"$ of the closed flux surface, which the left figure shows from the side.
    The thick grey line is the profile along $x$ (E25.meas05) and the dot is the probe (E25.meas04).
    The profiles along $y$ cross this plane at $z = 0$, at the depths #profile-depths.first() to #profile-depths.last() mm.],
) <E25-box-sketch>

The track is #box-sizes.standard.vacuum mm from the Mur face in the vacuum and from the two Mur faces along $y$.
The Mur face in the dielectric is #(box-sizes.standard.dielectric - calc.max(..gaps)) to #(box-sizes.standard.dielectric - calc.min(..gaps)) mm below the interface.
For a plane wave the second-order Mur condition @mur1981AbsorbingBoundaryFdtd[Eq. (12)] gives the reflection coefficient $-((1 - cos psi)\/(1 + cos psi))^2$, where $psi$ is the angle between the wave vector and the normal of the face (deduction by substitution).
For a field that decays along the normal $cos psi$ is imaginary, and the face reflects it completely.
A wave that meets the face nearly parallel, with $cos psi$ near zero, is also reflected almost completely.
The runs of E25-L measure how much the Mur faces change the results.
The Mur faces along $y$ cross the dielectric interface. E21 also has Mur faces on which the permittivity changes (@sec-O1VS-mur, open point).

=== Source without its mean along $z$ <E25-mean-along-z>
The box is periodic along $z$, so the source is a train of bunches with the distance $L_z$.
Its mean along $z$ is the line charge $(Q\/L_z) w_i^x w_j^y$ on the cells $(i, j, k)$ of all $k$ (@E25-amounts), which moves with $beta$, a line current.
In an open plane this line charge has no static field: its potential is the logarithm of the distance, without a finite value at infinity.
A static potential satisfies the second-order Mur condition @mur1981AbsorbingBoundaryFdtd[Eq. (12)] only if its second derivatives along the face add to zero.
The potential of a line charge does not, so the Mur update would change the potentials in every step (deduction).
The update in the interior and the Mur update act in the same way on every cell layer $k$, so each wavenumber $k_z = 2 pi m\/L_z$, and with it each frequency $f_m$, is a separate problem on the mesh (deduction).
E25 therefore removes the mean along $z$, the part with $m = 0$, from the source, and this part of the field then stays zero.
This changes no measured quantity, because every measurement is at a frequency $f_m$ with $m >= 1$.
The reference describes one bunch, and its spectrum at $f > 0$ does not contain the mean of a train.

=== Mesh
The cells have $h_x = h_y = 1\/p$ mm and $h_z = h_x\/2$, with $p$ cells per millimeter along $x$ and $y$ on the levels of @E25-levels.
On every level the planes $x = 0$, $x = a$, $y = 0$ and $z = 0$ are planes of cell faces.
With cell indices $(i, j, k)$ that start at zero, the cell $(0, 0, 0)$ has its lower corner at $(a - #box-sizes.standard.dielectric, #(-box-sizes.standard.half-y), #box-z.at(0))$ mm
(large box: $(a - #box-sizes.large.dielectric, #(-box-sizes.large.half-y), #box-z.at(0))$ mm).

The time step is $h_t = L_z\/(beta M)$, where $M$ is the smallest integer with $h_t <= #safety-factor thin h_"max"$, and
$h_"max" = (h_x^(-2) + h_y^(-2) + h_z^(-2))^(-1\/2)$ is the stability bound of the Standard stencil in the vacuum (`maxStableTimeStep()`).
A pass, the time $L_z\/beta$ in which the bunch crosses the box once, is then exactly $M$ steps.
The source repeats after $M$ steps, so that each $f_m$ is a whole multiple of the frequency resolution of a gate of whole passes.
The program gives this $h_t$ itself to `ChDRSimulationManager` (`ChdrSolverSettings::timeStep_m`), which checks it against $h_"max"$.
The factor $h_t\/h_"max"$ is between #rounded(calc.min(..levels.map(effective-safety)), digits: 4) and #rounded(calc.max(..levels.map(effective-safety)), digits: 4) on the levels of E25, in place of #safety-factor.

#figure(
  table(
    columns: 9,
    inset: 4.5pt,
    align: (right, right, center, right, right, right, right, right, left),
    stroke: 0.4pt,
    table.header(
      [$p$],
      [$h_z$ (mm)],
      [$N_x times N_y times N_z$],
      [Cells ($10^6$)],
      [$M$],
      [$h_t\/h_"max"$],
      [$h_t\/h_z$],
      [$L_z\/(4 h_z)$],
      [Radiation on the mesh],
    ),
    ..levels
      .map(p => (
        [#p],
        [#rounded(h-z(p), digits: 4)],
        [#cell-counts(p, "standard").map(str).join($times$)],
        [#million-cells(p, "standard")],
        [#steps-per-pass(p)],
        [#rounded(effective-safety(p), digits: 4)],
        [#rounded(courant-z(p), digits: 4)],
        [#rounded(cells-per-wavelength(p, 4), digits: 0)],
        [#if band-frequencies(p).len() == 0 [none] else [#band-frequencies(p).map(m => $f_#m$).join(", ")]],
      ))
      .flatten(),
  ),
  caption: [The levels of E25 in the box of #box-sizes.standard.half-y mm. The large box has #million-cells(2, "large") million cells on $p = 2$.
    $L_z\/(4 h_z)$ is the number of cells per wavelength along $z$ at the frequency $f_4$.
    The last column lists the frequencies $f_m$, $m <= 4$, at which the mesh carries a vacuum wave that is slower than $beta$ along $z$, so that the bunch radiates on the mesh (@E25-band).],
) <E25-levels>

On the coarse level $h_x = sigma_perp$. The bunch-width case shows the effect of this.

== Experiment E25 solver configuration <E25-solver-configuration>
#table(
  columns: (1fr, 3.2fr),
  inset: 6pt,
  align: left + top,
  stroke: 0.5pt,
  [Solver], [`ChdrSolver<StandardSolverPeriodic>` of `ChDRSimulationManager<>`, as in E21 and E24. O1VS with $alpha = 1$, Standard stencil, staggered placement, R2],
  [Material], [$epsilon_r = #epsilon-r$ in the cells with $x < 0$, $epsilon_r = 1$ in all other cells],
  [Faces of the box], [Periodic along $z$. Second-order Mur faces along $x$ and $y$ with the speed of each cell, `MurSpeed::local()` (@sec-O1VS-mur)],
  [Domain], [The box of @E25-box],
  [Levels], [$p = #levels.map(str).join(", ")$ (@E25-levels)],
  [Time step], [$h_t = L_z\/(beta M)$ (@E25-levels)],
  [Source], [Written before every step (@E25-source-section)],
  [Start], [Potentials at two times (@E25-start)],
)

E25 has four cases: the main case, its control without the dielectric, and two cases that each change one thing.

#figure(
  table(
    columns: 3,
    inset: 5pt,
    align: left,
    stroke: 0.4pt,
    table.header([Case], [Differs from E25 in], [Purpose]),
    [E25], [], [main case: the four gaps on $p <= #levels.at(-2)$, the gaps #finest-level-gaps.map(str).join(" and ") mm on $p = #levels.last()$],
    [E25-C], [$epsilon_r = 1$ in every cell], [control: radiation of the mesh without the dielectric. One run per level $p <= 6$ serves all gaps],
    [E25-L], [the large box (@E25-box)], [box-size case: $a = 2$ and 8 mm on $p = 2$],
    [E25-W], [$sigma_perp = #sigma-perp-wide$ mm], [bunch-width case: $a = #wide-gap$ mm on $p = 2$],
  ),
  caption: [The cases of E25.],
) <E25-cases>

On $p = #levels.last()$ the main case has the gap 3 mm of the report (@E25-report-focus) and the gap 8 mm, where the dispersion of the mesh changes the decay through the vacuum most (@E25-expected).
The gaps 2 and 5 mm end at $p = #levels.at(-2)$.

A control run has the box, the mesh, the time step and the bunch of the main runs of its level.
It measures E25.meas01 to E25.meas03 for each gap $a$ at the places of that gap, and E25.meas08.
$p = 8$ has no control run: there the bunch radiates on the mesh at no measured frequency (@E25-levels), and $P_"U"$ of the main runs shows radiation of the mesh that leaves upward.
E25-L and E25-W have no control: the error of the box is identified approximately, not frequency by frequency,
and a wider bunch changes the radiation of the mesh on $p = 2$ very little, because this radiation has small transverse wavenumbers.

== Experiment E25 source <E25-source-section>
The source has the places and times of E24 (@E24-continuity): $rho_bold(i)^(n+1\/2)$ at the cell centers and $J_(z,bold(i)+bold(delta)_z^J)^n$ on the positive $z$-faces, with the offsets $bold(delta)_d^F$ of @sec-spatial-placement. $J_x$ and $J_y$ are zero.
E25 writes amounts, as E24 (@E24-amounts), with the cell widths $h_x$, $h_y$ and $h_z$.
For the cell with the center $(x_i, y_j, z_k)$ let
$
  w_i^x = cal(N)_(sigma_perp)(x_i + h_x\/2 - a) - cal(N)_(sigma_perp)(x_i - h_x\/2 - a), quad
  w_j^y = cal(N)_(sigma_perp)(y_j + h_y\/2) - cal(N)_(sigma_perp)(y_j - h_y\/2),
$
with $cal(N)_sigma (x) = 1/2 op("erf")(x\/(sqrt(2) sigma))$ ($Phi_sigma$ in E24). The train of bunches contributes
$
  rho_bold(i)^(n+1\/2) & = Q/(h_x h_y h_z) thin w_i^x w_j^y
  sum_l [cal(N)_(sigma_z)(z_k + h_z\/2 - beta t_(n+1\/2) + l L_z) - cal(N)_(sigma_z)(z_k - h_z\/2 - beta t_(n+1\/2) + l L_z)]
  - Q/(h_x h_y L_z) thin w_i^x w_j^y, \
  J_(z,bold(i)+bold(delta)_z^J)^n & = Q/(h_x h_y h_t) thin w_i^x w_j^y
  sum_l [cal(N)_(sigma_z)(z_k + h_z\/2 - beta t_(n-1\/2) + l L_z) - cal(N)_(sigma_z)(z_k + h_z\/2 - beta t_(n+1\/2) + l L_z)]
  - (beta Q)/(h_x h_y L_z) thin w_i^x w_j^y.
$ <E25-amounts>
The sum over $l$ takes the three copies of E24 (@E24-amounts-gaussian).
The last terms remove the mean along $z$ (@E25-mean-along-z).
The sum of the first term of $rho$ over $k$ is $Q w_i^x w_j^y \/ (h_x h_y h_z)$ times one, because the differences telescope.
The mean of the first term of $J_z$ over $k$ is $beta$ times the mean of $rho$, up to the terms $exp(-2 pi^2 sigma_z^2\/h_z^2)$ of the sampling of a smooth periodic function, which are zero in double precision (deduction).
The last terms are constant in time and along $z$, so the continuity residual $C$ of @E24-continuity with $h_z$ in place of $h$ stays zero.
$t_n = n h_t$, and at $t = 0$ the center of the bunch is at $z = 0$.

== Experiment E25 reference <E25-reference>
The reference is `1d/chdr_1d.py` with a `BeamCase` object of the gap $a$, the kinetic energy 60 MeV, the duration $sigma_z\/v$, the charge 5 nC and $epsilon_r = #epsilon-r$, at the exact frequencies $f_m$.
Its time transform has the kernel $e^(+i omega t)$ and the forward factor one (`1d/README.md`, "Equations and normalization"), as the transform of `FourierProbe` (`opt-in/diagnostics/README.md`, "Fourier probe").
The electron passes $z = 0$ at $t = 0$, as the bunch on the mesh.
E25 uses three functions of `chdr_1d.py`.
- `spectralRadiation` gives the energy that enters the dielectric per trajectory length and per frequency, and the work of the reflected field on the electron, both in J/(m Hz).
  They are the columns `single_electron_J_per_m_per_Hz` and `work_check_J_per_m_per_Hz` of `spectrum.csv`.
- `reconstructFields` gives the complex field $tilde(vb(E))$ and $tilde(vb(H))$ of one electron at a point. E25 evaluates it at the place of every compared sample.
- `solveMode` gives the transmitted field of one transverse wave $k_y$. The analysis uses it only to show the effect of the window along $y$ of E25.meas06.

The reference of the bunch is the reference of one electron times $b(f_m)$ for a field and times $b(f_m)^2$ for an energy (@E25-bunch-factor).
The values on the mesh are converted to SI units with the factors of `UnitSystem`.

=== From the periodic box to one passage <E25-one-passage>
On the mesh the field is periodic in time with the period of a pass, $M$ steps.
Let $hat(F)$ be the transform of a gate of $N = #gate-passes M$ steps with the periodic Hann window $op("hann")(n - n_g) = (1 - cos(2 pi (n - n_g)\/N))\/2$ on the solves $n_g <= n < n_g + N$ of the gate, as `FourierProbe` forms it (`ProbeWindow::Hann`, @E25-gated-transform).
At the frequency $f_m$ the transform of one passage of the bunch is
$
  tilde(F)(f_m) = (L_z\/beta)/(N h_t) thin 2 hat(F) = hat(F)/#passage-divisor
$ <E25-passage>
(deduction: the cosine of the window moves the frequency by $plus.minus 1\/N$ cycles per step, where a sequence with the period $M$ has no content, so the window gives half the transform of the rectangle window.
The gate holds #gate-passes periods, and the transform of one period is the transform of one passage).
An energy per frequency is a product of two transforms and gets the factor $1\/#calc.pow(passage-divisor, 2)$.
The passage covers the length $L_z$ of the track, so the energy per trajectory length is the energy of the passage divided by $L_z$.

== Experiment E25 start <E25-start>
The solver needs $A_z$ at $t_0$ and $t_(-1)$, and $phi$ at $t_(1\/2)$ and $t_(-1\/2)$ (@sec-time-placement).
The start is the steady state of the mesh in the vacuum for one bunch in an open plane,
the potentials at the two times that one step of the vacuum update maps to the same potentials moved by $beta h_t$ along $z$.
All cells get these vacuum values, also the cells of the dielectric.
The response of the dielectric starts from zero at $t = 0$.

E24 built the steady state of the mesh from the Fourier modes of a periodic box (@E24-mesh-state).
Along $x$ and $y$ that would be a lattice of bunches with the periods of the box.
Its field at the dielectric interface would contain the field of the neighboring bunches, because the part of the field with $k_y = 0$ decays along $x$ over $gamma v\/(2 pi f)$, which is #rounded(evanescent-length(4), digits: 0) mm at $f_4$ and #rounded(evanescent-length(1), digits: 0) mm at $f_1$ (`leastEvanescentLength` of `chdr_1d.py`).
E25 therefore keeps the Fourier series only along $z$ and solves along $x$ and $y$ on an open mesh.

For $m != 0$ let $k_z = 2 pi m\/L_z$, and let $K_z$ and $Omega$ be the symbols of @E24-mesh-symbols with $h_z$ in place of $h$.
For a wavenumber $k_y$ along $y$ let $K_y = (2\/h_y) sin(k_y h_y\/2)$ and
$
  xi^2 (k_y) = K_y^2 + K_z^2 - Omega^2.
$ <E25-q>
One step of the vacuum update maps the state $e^(i (k_y y + k_z (z - beta t))) Psi_i$ to the same state moved by $beta h_t$ if $xi^2 Psi_i - (Psi_(i+1) - 2 Psi_i + Psi_(i-1))\/h_x^2$ equals the source $zeta_i$ of these wavenumbers at the cell $i$ (deduction as for @E24-mesh-state).
On a mesh that is open along $x$ the solution is $Psi_i = sum_(i') cal(G)_(i - i') zeta_(i')$ with
$
  cal(G)_(i - i') = h_x^2 e^(-lambda abs(i - i'))/(2 sinh lambda), quad (4/h_x^2) sinh^2 (lambda/2) = xi^2
$ <E25-green>
(deduction by substitution). For $xi^2 > 0$, $lambda$ is real and positive.
For $xi^2 < 0$, $lambda = -i tau$ with $0 < tau < pi$, and $e^(-lambda abs(i - i')) = e^(i tau abs(i - i'))$ is the wave that leaves the bunch for $m > 0$.
Along $y$ the source is the transform $hat(w)^y$ of the weights $w_j^y$, and the state is the inverse transform:
$
  phi_bold(i)^(n+1\/2) & = 2 op("Re") sum_(m=1)^(m_"max") hat(rho)_m thin e^(i k_z (z_k - beta t_(n+1\/2)))
  1/(2 pi) integral_(-pi\/h_y)^(pi\/h_y) e^(i k_y y_j) thin hat(w)^y (k_y) sum_(i') cal(G)_(i - i') (k_y) thin w_(i')^x dd(k_y), \
  A_(z,bold(i)+bold(delta)_z^A)^n & = 2 op("Re") sum_(m=1)^(m_"max") hat(J)_m thin e^(i k_z (z_k + h_z\/2 - beta t_n))
  1/(2 pi) integral_(-pi\/h_y)^(pi\/h_y) e^(i k_y y_j) thin hat(w)^y (k_y) sum_(i') cal(G)_(i - i') (k_y) thin w_(i')^x dd(k_y),
$ <E25-start-state>
with $hat(w)^y (k_y) = h_y sum_(j') w_(j')^y e^(-i k_y y_(j'))$ and the coefficients of the amounts along $z$,
$
  hat(rho)_m = Q/(h_x h_y L_z) e^(-k_z^2 sigma_z^2\/2) op("sinc") (k_z h_z)/2, quad
  hat(J)_m = (beta Q)/(h_x h_y L_z) e^(-k_z^2 sigma_z^2\/2) op("sinc") (beta k_z h_t)/2
$
(@E24-source-coefficients for one direction).
The sum includes the $m$ with $e^(-k_z^2 sigma_z^2\/2) >= 10^(-20)$, which are $m <= m_"max" = #highest-source-index$.
The term $m = 0$ is missing because the source has no mean along $z$ (@E25-mean-along-z).

The integrand of @E25-start-state is finite except where $xi = 0$. There it grows as $abs(xi)^(-1)$, which is integrable along $k_y$.
For each $m$ the program evaluates the integral at all cells to $10^(-12)$ of its largest magnitude over these cells.
A relative accuracy per cell is not possible where the integral passes through zero.
The program records the largest error estimate relative to this magnitude and refuses a start above $10^(-12)$.
For the amounts $Omega hat(rho)_m = K_z hat(J)_m$, so the gauge residual and Gauss's law of the vacuum are zero for this start (deduction as in @E24-start-mesh).

=== Radiation of the bunch on the mesh <E25-band>
$xi^2 < 0$ occurs for small $abs(k_y)$ when $Omega > K_z$, that is when the mesh carries a vacuum wave with the wavenumber $k_z$ that is slower than $beta$ along $z$.
The bunch then radiates on the mesh at the frequency $f_m$, also without the dielectric, and the steady state contains this radiation in the whole plane.
In the continuum $Omega < K_z$ always holds, because $beta < 1$.
The last column of @E25-levels lists these frequencies.

=== Consequence for the residuals <E25-start-residuals>
The vacuum values do not satisfy the identities of the dielectric.
In a cell $bold(i)$ of the dielectric away from the interface the gauge residual of E25.meas08 is $G_bold(i)^0 = (epsilon_r^2 - epsilon_r)(phi_bold(i)^(1\/2) - phi_bold(i)^(-1\/2))\/h_t$ at the start,
because the vacuum start has $sum_d (D_d^- A_d^0)_bold(i) = -(phi_bold(i)^(1\/2) - phi_bold(i)^(-1\/2))\/h_t$.
In the cells next to the interface the residual of Gauss's law is not zero either, because $epsilon_d E_x$ jumps where $epsilon_d$ jumps (deduction).
These residuals then evolve with the update (E25.meas08).

== Experiment E25 gates <E25-gates>
A run has #total-passes passes (#rounded(total-passes * pass-ns, digits: 2) ns): #wait-passes passes (#rounded(wait-passes * pass-ns, digits: 2) ns) of waiting time and then #gate-count gates of #gate-passes passes (#rounded(gate-passes * pass-ns, digits: 2) ns) each.
The gate $g = 1, ..., #gate-count$ contains the solves $n$ with $n_g <= n < n_g + N$, where $n_g = #gate-passes g M$ and $N = #gate-passes M$.
With R2 the fields after the solve $n$ are $vb(E)^(n-1\/2)$ and $vb(B)^(n-1\/2)$, at the time $t_(n-1\/2)$ (`LevelContract::halfStepLabel`).
For a sample $X^(n-1\/2)$ of the solve $n$ the gate $g$ gives
$
  hat(X)_g (nu_m) = h_t sum_(n = n_g)^(n_g + N - 1) op("hann")(n - n_g) thin X^(n-1\/2) thin e^(2 pi i nu_m (n - 1\/2)), quad nu_m = m\/M,
$ <E25-gated-transform>
with the periodic Hann window of @E25-passage.
This is the transform of `FourierProbe` (`FourierProbe.h`, documentation of the class), with $nu_m$ in cycles per step.

For a gated quantity the result is $hat(X)_#gate-count$, from the last gate.
The change from gate to gate is
$
  Delta_g (X) = abs(hat(X)_g - hat(X)_(g-1)) / abs(hat(X)_#gate-count), quad g = 2, ..., #gate-count.
$ <E25-gate-change>
The dielectric starts from zero at all $z$ at once, and the start leaves free waves in the box.
In the dielectric a free wave with the wavenumber $k_z$ of the frequency $f_m$ and a small transverse wavenumber has a frequency near $f_m\/(sqrt(epsilon_r) beta) =#rounded(1 / (refractive-index * beta-beam), digits: 3) f_m$, and the interface reflects it totally.
Its frequency is at least #rounded(gate-passes * (1 - 1 / (refractive-index * beta-beam)), digits: 1) $m$ times the frequency resolution $1\/(N h_t)$ of the gate away from $f_m$.
The side lobes of the Hann window fall with the third power of this frequency difference, those of the rectangle window with the first power (deduction from the transforms of the two windows).
In the vacuum a free wave with the wavenumbers $(k_x, k_y, k_z)$ has a frequency above $f_m$ by about $(k_x^2 + k_y^2 + k_z^2\/gamma^2)\/(4 pi k_z)$ (deduction from $omega^2 = k_x^2 + k_y^2 + k_z^2$ and $omega_m = beta k_z$).
For $k_x^2 + k_y^2 < 4 pi k_z\/(N h_t)$ this is less than the frequency resolution, and no window separates the wave from $f_m$.
These are the waves that vary along $x$ and $y$ over more than #rounded(in-gate-wavelength(4), digits: 0) mm at $f_4$ and #rounded(in-gate-wavelength(1), digits: 0) mm at $f_1$.
They meet the Mur faces nearly parallel and are reflected almost completely (@E25-box).
They belong to the part of the field with small $abs(k_y)$, which also causes the error of the box.
They change the transform only slowly from gate to gate, so $Delta_g$ is smaller than the part of the transform that they cause.

== Experiment E25 measurements <E25-measurements>
E25.meas01 and E25.meas04 to E25.meas07 measure the five things of the introduction.
E25.meas02, E25.meas03 and E25.meas08 measure what limits them: the radiation of the bunch on the mesh, the energy that the box misses, the consistency of flux and work, and the constraints.
The component $d$ of the field $F$ of the cell $bold(i)$ is $F_(d,bold(i)+bold(delta)_d^F)$, at its own place in the cell (@sec-spatial-placement), with $bold(delta)_d^H = bold(delta)_d^B$.
A gated sample is $hat(F)_(d,bold(i)+bold(delta)_d^F)(nu_m)$ of @E25-gated-transform, and its amplitude of one passage is $tilde(F)_(d,bold(i)+bold(delta)_d^F)(f_m)$ of @E25-passage.
A reference value is always evaluated at the place of the sample that it is compared with.
The relative error of a complex quantity $X$ against its reference $X^"ref"$ is $op("err")(X) = abs(X - X^"ref")\/abs(X^"ref")$, with $abs(X)$ the Euclidean norm for a vector.
$j_0$ denotes the cell layer with $0 < y < h_y$, and $k_0$ the cell layer with $0 < z < h_z$.

=== E25.meas01: Energy into the dielectric
The surface $S_"D"$ is the set of the positive $x$-faces of the cells with $-h_x < x < 0$ and $abs(y) < Y_"side"$, over the whole period along $z$.
$Y_"side" = #box-sizes.standard.side$ mm, and $Y_"side" = #box-sizes.large.side$ mm in the large box.
These faces lie on the dielectric interface.
`SpectralFlux` (`opt-in/diagnostics/SpectralFlux.h`) forms the spectral flux $Phi_"D" (nu_m)$ through $S_"D"$ with the orientation $-vb(e)_x$, into the dielectric.
At the ends $y = plus.minus Y_"side"$ the program applies the factors of E25.meas02.
It pairs the gated $vb(E)$ and the gated averaged $vb(B)$ as the energy balance of the scheme pairs them.
The energy per trajectory length and per frequency of one passage is
$
  P_"D" (f_m) = U_0/c_"vac" thin (Phi_"D" (nu_m))/(#calc.pow(passage-divisor, 2) thin L_z)
$ <E25-flux-si>
in J/(m Hz), with the energy scale $U_0$ of `UnitSystem` (@units) and $L_z$ in normalized units (@E25-one-passage).
The factor $U_0\/c_"vac"$ converts an energy times a time per length, because the time scale is $L_0\/c_"vac"$ (@units-scale-relation-t).
The reference is the first value of `spectralRadiation` times $b(f_m)^2$.
The surface ends at $abs(y) = Y_"side"$. The energy that crosses the interface between this plane and the Mur face is not counted.

*Purpose:* $P_"D"$ is the main result of E25: the energy of the Cherenkov diffraction radiation.

=== E25.meas02: Energy that leaves the vacuum around the bunch elsewhere
The surface $S_"D"$, the surface $S_"U"$ and two side surfaces $S_plus.minus$ close a region of the vacuum around the bunch.
$S_"U"$ is the set of the positive $x$-faces of the layer of cells below the plane $x = a + 8 sigma_perp$, with $abs(y) < Y_"side"$, oriented along $+vb(e)_x$.
$S_plus.minus$ are the cell faces on the planes $y = plus.minus Y_"side"$ with $0 < x < a + 8 sigma_perp$, oriented along $plus.minus vb(e)_y$.
`SpectralFlux` forms $Phi_"U" (nu_m)$ and $Phi_"side" (nu_m)$, the sum over both side surfaces, and @E25-flux-si converts them to $P_"U"$ and $P_"side"$.

Where two of the surfaces meet, one product of each surface has its samples on the plane of the other surface:
$chevron.l hat(E)_y chevron.r hat(B)_z^*$ of $S_"D"$ and $S_"U"$ on the planes $y = plus.minus Y_"side"$, and $chevron.l hat(E)_x chevron.r hat(B)_z^*$ of $S_plus.minus$ on the planes $x = 0$ and $x = a + 8 sigma_perp$,
with the mean $chevron.l dot chevron.r$ along the normal of `SpectralFlux`.
These products get the factor $1\/2$, so that the four fluxes are the exact boundary terms of the energy of the region.
This is the trapezoid rule that the summation by parts over the region gives (deduction).
`SpectralFlux` returns the summands of each cell, and the program applies the factors to them.
A product of a cell lies on the positive face of the cell along the direction of its component of $vb(E)$.
The samples of $chevron.l hat(E)_x chevron.r hat(B)_z^*$ on $x = 0$ therefore belong to the layer of cells $-h_x < x < 0$, and those of $chevron.l hat(E)_y chevron.r hat(B)_z^*$ on $y = -Y_"side"$ to the row of cells $-Y_"side" - h_y < y < -Y_"side"$.
The program adds this layer to $S_plus.minus$ and this row to $S_"D"$ and $S_"U"$.
In the added cells the product on the plane gets the factor $1\/2$ and the other product the factor zero.
In the continuum $P_"U"$ is zero:
above the bunch the field of the bunch and the reflected wave both decay with $e^(-kappa x)$ for each $(k_y, k_z)$, so their sum carries no mean flux along $x$ (deduction from `solveMode`).
$P_"side"$ is not zero in the continuum.
It is the energy that flows along $y$ out of the region and enters the dielectric at $abs(y) > Y_"side"$, and it belongs to the error of the box.

*Purpose:* $P_"U"$ is the radiation of the bunch on the mesh that leaves upward.
Together with E25.meas03 the three fluxes close the energy balance of the region.

=== E25.meas03: Work on the bunch
The set $cal(W)$ of the work holds the cells $bold(i)$ with $abs(x_i - a) <= 8 sigma_perp$, $x_i > 0$ and $abs(y_j) <= 8 sigma_perp$, over the whole period along $z$.
They lie inside the closed surface of E25.meas02.
Outside them $J_z$ is below $10^(-13)$ of its largest value, except in the dielectric.
At $a = 2$ mm the bound $x_i > 0$ leaves out the share #rounded(dielectric-share(2, sigma-perp) * 1e5, digits: 1) $times 10^(-5)$ of the charge that lies in the dielectric (@E25-setup).
Let
$
  overline(J)_(z,bold(i)+bold(delta)_z^J)^(n-1\/2) = 1/2 (J_(z,bold(i)+bold(delta)_z^J)^n + J_(z,bold(i)+bold(delta)_z^J)^(n-1))
$
be the current at the time and the place of $E_(z,bold(i)+bold(delta)_z^E)^(n-1\/2)$, because $bold(delta)_z^J = bold(delta)_z^E$.
At the observation after the solve $n$ the source field holds $J^(n-1)$, the current of the time $t_(n-1)$ that this solve used.
A channel of `FourierProbe` for `Quantity::Current` of `LevelContract` gates it on the cells of $cal(W)$ with the phase of this time:
$
  hat(J)_(z,bold(i)+bold(delta)_z^J) (nu_m) = h_t sum_(n = n_g)^(n_g + N - 1) op("hann")(n - n_g) thin J_(z,bold(i)+bold(delta)_z^J)^(n-1) thin e^(2 pi i nu_m (n - 1)).
$
The transform of @E25-gated-transform of the mean current is then
$
  hat(overline(J))_(z,bold(i)+bold(delta)_z^J) (nu_m) = cos(pi nu_m) thin hat(J)_(z,bold(i)+bold(delta)_z^J) (nu_m).
$ <E25-mean-current>
This is a deduction. The half with $J^n$ is the transform with the window moved by one step.
The source repeats after $M$ steps, so this move does not change the transform at $nu_m$ (@E25-one-passage), and the phases $e^(plus.minus i pi nu_m)$ of the two halves add to $2 cos(pi nu_m)$.
$hat(E)_z$ and $hat(J)_z$ then come from one transform with one window and one time origin.
The energy that the field takes from the bunch is
$
  W(nu_m) = -2 h_x h_y h_z sum_(bold(i) in cal(W)) op("Re") [hat(E)_(z,bold(i)+bold(delta)_z^E) (nu_m) thin hat(overline(J))_(z,bold(i)+bold(delta)_z^J) (nu_m)^*].
$ <E25-work>
This is the source term of the energy balance of the scheme:
with the discrete Ampère law $epsilon (vb(E)^(n+1\/2) - vb(E)^(n-1\/2))\/h_t = op("curl")_- vb(B)^("raw", n) - vb(J)^n$ and the backward curl $op("curl")_-$, the energy of `SpectralFlux` changes in the step from $n - 1$ to $n$ by $-h_t h_x h_y h_z sum_bold(i) E_(z,bold(i)+bold(delta)_z^E)^(n-1\/2) overline(J)_(z,bold(i)+bold(delta)_z^J)^(n-1\/2)$ plus the flux terms (deduction).
@E25-flux-si converts $W$ to $P_"W"$. The reference is the second value of `spectralRadiation` times $b(f_m)^2$, the work of the reflected field.
In the continuum the field of the bunch alone does no work on it.

In the steady state, with whole periods in the gate and a zero gauge residual in the region and in one layer of cells around it,
$
  P_"W" = P_"D" + P_"U" + P_"side"
$ <E25-balance>
(deduction from the energy balance of `SpectralFlux` with the source term, summed over the region with the factors $1\/2$ of E25.meas02).
The layer around the region is necessary because the Ampère law of a sample of $vb(E)$ on a cell face contains the difference of $G\/chi$ between the two cells beside the face, with the gauge residual $G$ of E25.meas08 (deduction from @eq-O1VS-ThAd and the scalar update).
This layer contains the cells $-h_x < x < 0$ of the dielectric, where the start leaves $G != 0$ (@E25-start-residuals).
The analysis reports the remainder $P_"W" - P_"D" - P_"U" - P_"side"$.

*Purpose:* $P_"W"$ is the second energy of the reference.
It contains the radiation of the bunch on the mesh in all directions. The balance shows where this energy goes.

=== E25.meas04: Field at a probe in the dielectric
The probe is the cell $bold(i) = (i, j_0, k_0)$ with the lower corner $(-#probe-depth, 0, 0)$ mm.
`FourierProbe` gates $E_(d,bold(i)+bold(delta)_d^E)^(n-1\/2)$ and $B_(d,bold(i)+bold(delta)_d^B)^(n-1\/2)$ for $d = x, y, z$.
With @E25-passage and the factors of `UnitSystem` they give $tilde(E)_(d,bold(i)+bold(delta)_d^E)$ in V s/m and $tilde(H)_(d,bold(i)+bold(delta)_d^H) = tilde(B)_(d,bold(i)+bold(delta)_d^B)\/mu_0$ in A s/m.
The reference is `reconstructFields` at the place of each component times $b(f_m)$.
The analysis reports $op("err")(tilde(vb(E)))$ and $op("err")(tilde(vb(H)))$ for each frequency $f_m$.

*Purpose:* the complex field of the radiation at one point, with its phase.
This is what a detector in the dielectric would measure.

=== E25.meas05: Profile along $x$
The profile along $x$ is the set of the cells $(i, j_0, k_0)$ with centers $-#profile-depth <= x_i <= a - 4 sigma_perp$ mm.
For $a = 2$ mm it ends at the interface.
For each cell $bold(i)$ of the profile `FourierProbe` gates $E_(x,bold(i)+bold(delta)_x^E)^(n-1\/2)$, $E_(z,bold(i)+bold(delta)_z^E)^(n-1\/2)$ and $B_(y,bold(i)+bold(delta)_y^B)^(n-1\/2)$ at the four frequencies $f_m$, and the conversion is that of E25.meas04.
These three components lie at $y = h_y\/2$. The other three are odd in $y$ and are compared on the profiles along $y$ of E25.meas06.
$E_x$ has samples on the interface $x = 0$, where the continuum $E_x$ jumps.
There the analysis compares $epsilon_(x,bold(i)+bold(delta)_x^E) tilde(E)_(x,bold(i)+bold(delta)_x^E)$, with the relative face permittivity of @eq-O1VS-epsd, with the normal component of $epsilon_r tilde(vb(E))$ of the reference, which is continuous.
The upper end keeps the profile outside the bunch, where @E25-bunch-factor holds.
The analysis reports the error $abs(X - X^"ref")$ of each component along $x$, relative to the largest $abs(X^"ref")$ of that component on the profile.

In the steady state the field at the frequency $f_m$ depends on $z$ only through $e^(i k_z z)$.
At $f_m$ the source has the single wavenumber $k_z$ on the mesh, and the update does not change along $z$ (deduction).
The profile therefore gives the field at $f_m$ in the whole plane $y = h_y\/2$ between its two ends,
$
  H_(y,bold(i)+bold(delta)_y^H) (z) = 2 op("Re") [tilde(H)_(y,bold(i)+bold(delta)_y^H) e^(i k_z (z - z^(H_y)))]
$ <E25-profile-plane>
up to a constant factor, at a fixed time, with the place $z^(H_y)$ of the sample.
In the dielectric its wave fronts have the Cherenkov angle.

*Purpose:* the field through the interface, from the dielectric into the vacuum below the bunch, and an image of the wave fronts of the radiation.

=== E25.meas06: Amplitudes of the transmitted waves, TE and TM
The profile $q$ along $y$ is the set of the cells $(i_q, j, k_0)$ whose lower $x$-faces lie at $x = -(#profile-spacing q - 1)$ mm, for $q = 1, ..., #profile-depths.len()$, so at the depths #profile-depths.first() to #profile-depths.last() mm,
without the outermost cell at each Mur face along $y$, whose potentials the Mur update sets.
These two cells lie outside the window along $y$ below.
For each cell $bold(i)$ of the profile `FourierProbe` gates $E_(d,bold(i)+bold(delta)_d^E)^(n-1\/2)$ and $B_(d,bold(i)+bold(delta)_d^B)^(n-1\/2)$ for $d = y, z$ at the four frequencies $f_m$.
These are the components along $vb(e)_"tr"$ below.
For $F = E, H$ and $d = y, z$ let $y_j^(F_d)$ and $z^(F_d)$ be the coordinates of the place of $F_(d,(i_q,j,k_0)+bold(delta)_d^F)$.
The window along $y$ has the half-width $Y_"w" = #box-sizes.standard.window$ mm (large box: #box-sizes.large.window mm), one millimeter inside the Mur faces, and is the same on every level:
$
  breve(F)_(d,q)(k_y) = h_y sum_(j: abs(y_j^(F_d)) < Y_"w") cos^2 ((pi y_j^(F_d))/(2 Y_"w")) thin tilde(F)_(d,(i_q,j,k_0)+bold(delta)_d^F) thin e^(-i (k_y y_j^(F_d) + k_z z^(F_d))).
$ <E25-profile-transform>
The plane $y = 0$ is a plane of cell faces, so the sample places of each component are symmetric about $y = 0$.
With $vb(breve(E))_q$ and $vb(breve(H))_q$ the vectors $(0, breve(E)_(y,q), breve(E)_(z,q))$ and $(0, breve(H)_(y,q), breve(H)_(z,q))$ and
$
  vb(e)_"tr" = 1/sqrt(k_y^2 + k_z^2) thin (0, -k_z, k_y),
$
the TE and TM amplitudes are
$
  T_"TE" = vb(breve(E))_q dot vb(e)_"tr", quad T_"TM" = vb(breve(H))_q dot vb(e)_"tr".
$ <E25-te-tm>
$vb(e)_"tr"$ is the vector `transverse` of `solveMode`.
@E25-te-tm are the components along it of the transmitted field, which `solveMode` gives at $x = 0$ as `(1 + reflectionTE) * electricTE` and `(1 + reflectionTM) * magneticTM`.
The reference is the same sum over the reference field at the same sample places (`reconstructFields` times $b(f_m)$).
The analysis reports $T_"TE"$ and $T_"TM"$ of the profile $q = #amplitude-depth$ for the 31 wavenumbers $k_y = 0, k_"c" \/ 20, ..., 30 k_"c" \/ 20$,
with the error $abs(T - T^"ref")$ relative to the largest $abs(T^"ref")$ of the same polarization and frequency $f_m$.

The window along $y$ is necessary because the profile is finite.
The transform along $y$ then mixes the waves within about $2 pi\/Y_"w"$ of $k_y$.
The same window along $y$ acts on the reference, so the comparison holds for the mixed waves.
The box does not resolve $abs(k_y) < pi\/(#box-sizes.standard.half-y "mm")$.

*Purpose:* the transmitted field of each wave, separated as the reference separates it.
The bunch is symmetric about $y = 0$, so $T_"TE"$ is zero at $k_y = 0$ on the mesh as in the reference. The TE part is compared at $k_y != 0$.

=== E25.meas07: Angle of the transmitted waves
For a uniform medium without source a component of one transmitted wave is $u(x) = u^- e^(-i k_x x) + u^+ e^(i k_x x)$ along $x$, with the wave $u^+$ that the Mur face in the dielectric reflects.
For the samples at $x$ and $x plus.minus s$ it satisfies
$
  u(x + s) + u(x - s) = 2 cos(k_x s) thin u(x)
$ <E25-recurrence>
for every $u^-$ and $u^+$. This holds on the mesh as well, because a wave of the mesh is also an exponential of the cell index (deduction).
With the amplitudes of E25.meas06 and the spacing $s_m = #profile-spacing Delta q_m$ mm,
$
  2 cos(k_x s_m) & = (op("Re") sum_q sum_(F,d) (breve(F)_(d,q+Delta q_m) + breve(F)_(d,q-Delta q_m)) thin breve(F)_(d,q)^*) / (sum_q sum_(F,d) abs(breve(F)_(d,q))^2), \
  cos theta & = k_z/sqrt(k_x^2 + k_y^2 + k_z^2),
$ <E25-angle>
with $0 <= k_x s_m <= pi$,
where $q$ runs over the profiles with $1 <= q - Delta q_m$ and $q + Delta q_m <= #profile-depths.len()$, and $(F, d)$ over $(E, y)$, $(E, z)$, $(H, y)$ and $(H, z)$,
with $Z_0 breve(H)$ in place of $breve(H)$ and $Z_0 = sqrt(mu_0\/epsilon_0)$, so that all four have the unit of $breve(E)$.
$s_m$ is the multiple of #profile-spacing mm closest to a quarter of the wavelength $2 pi\/k_"c"$ along $x$: #frequency-indices.map(m => [$s_#m = #fit-spacing(m)$]).join(", ") mm.
The reference $theta^"ref"$ is the same fit over the amplitudes of the reference.
The analysis reports $theta - theta^"ref"$ and $theta^"ref" - theta_"c"$ for $k_y = 0$, $k_"c"\/4$, $k_"c"\/2$ and $3 k_"c"\/4$.

The fit removes the wave from the Mur face in the dielectric, which a straight line through the phase does not.
$theta^"ref" - theta_"c"$ is the effect of the window along $y$, which mixes waves with different $k_x$.
It is a property of the measurement and not of the mesh.

*Purpose:* the Cherenkov angle of the radiation in the dielectric.
The mesh changes $k_x$ through its dispersion, and $k_z$ is exact at each frequency $f_m$.

=== E25.meas08: Continuity, gauge condition and Gauss's law with the permittivity
The continuity residual $C$ is that of @E24-continuity.
With the face permittivity $epsilon_d$ of @eq-O1VS-epsd and $chi_bold(i) = epsilon_bold(i)^2$,
$
  G_bold(i)^n & = sum_d (D_d^- (epsilon_d A_d^n))_bold(i) + chi_bold(i) (phi_bold(i)^(n+1\/2) - phi_bold(i)^(n-1\/2))/h_t, \
  Gamma_bold(i)^(n-1\/2) & = sum_d (D_d^- (epsilon_d E_d^(n-1\/2)))_bold(i) - rho_bold(i)^(n-1\/2).
$ <E25-medium-residuals>
The sum in $G$ is the weighted divergence of @eq-O1VS-g.
$G = 0$ is the discrete form of Chew's gauge $div (epsilon vb(A)) = -alpha epsilon^2 partial_t phi$ with $alpha = 1$ @chew2014generalizedgauge[Eqs. (15), (18)],
and $Gamma = 0$ is Gauss's law $div (epsilon vb(E)) = rho$ @chew2014generalizedgauge[Eq. (4)].
For $epsilon = 1$ they are the residuals of E24 (@E24-gauge-residual, @E24-gauss-residual).
In a cell where the scalar update and the vector updates of its six faces are those of @sec-O1VS-implementation, the update gives for $n >= 1$
$
  G^(n+1) - 2 G^n + G^(n-1) = h_t^2 [sum_d D_d^- (epsilon_d D_d^+ (G^n\/chi)) + C^n], quad
  Gamma^(n-1\/2) = -(G^n - G^(n-1))/h_t.
$ <E25-gauge-recurrence>
This is a deduction.
Apply $sum_d D_d^- epsilon_d$ to the vector update.
The divergence of $L_vb(h)^"Standard" A_d$ is $L_vb(h)^"Standard" sum_(d') D_(d')^- A_(d')$,
and the divergence of the vector of @eq-O1VS-ThAd is $sum_d D_d^- (epsilon_d D_d^+ (sum_(d') D_(d')^- (epsilon_(d') A_(d'))\/chi)) - L_vb(h)^"Standard" sum_(d') D_(d')^- A_(d')$ (@eq-O1VS-gamma, @eq-O1VS-g).
Multiply the scalar update by $chi$, take its difference between two successive steps, divide it by $h_t$ and add it.
The second relation follows as @E24-gauss-relation does, with the field of @E24-field-formula.
The face coefficient $epsilon_d$ is the same in the weighted divergence, in the scalar update and in the time term of the vector update, and this makes the two equations compatible.
It answers a part of the open point in @sec-O1VS-implementation for the interior cells.

The program evaluates the residuals in the cells that are at least two cells from every Mur face,
at step 0 and after every solve $n$ that is a multiple of $M$, up to $n = #total-passes M$, and reports $r_max$ and $r_2$ of @E24-residual-metrics.
After the solve $n$ these are $C_bold(i)^(n-1)$, $G_bold(i)^n$ and $Gamma_bold(i)^(n-1\/2)$, as in E24.meas01.
The denominator of @E24-residual-metrics contains the absolute values of the summands, with their factors $epsilon_d$ and $chi$.

*Purpose:* the balance @E25-balance assumes a zero gauge residual in the region and in one layer of cells around it (E25.meas03).
The start does not satisfy the identities of the dielectric (@E25-start), and the Mur update does not keep them.
The residuals show how large the violation is during the gates.

=== Expected behaviour <E25-expected-section>
These are predictions with their arguments, not sizes.
The analysis judges every measured number on its own, also where it matches a prediction.

#figure(
  table(
    columns: (1.2fr, 3fr, 2.4fr),
    inset: 5pt,
    align: left,
    stroke: 0.4pt,
    table.header([Quantity], [Expected behaviour], [Argument]),
    [$P_"D"$ (meas01)],
    [The difference between successive levels falls at second order at the frequencies without radiation of the bunch on the mesh. The difference to the reference tends to a value that is not zero, the error of the box.],
    [Dispersion of the Standard stencil in both media. Radiation of the bunch on the mesh that crosses $S_"D"$ (@E25-band). Reflection at the Mur faces.],

    [$P_"U"$ (meas02), $P_"D"$ of E25-C],
    [Positive at the frequencies of the last column of @E25-levels. Elsewhere zero up to the free waves of the start.],
    [@E25-band.],

    [$P_"side"$ (meas02)],
    [Small against $P_"D"$, and smaller in the large box.],
    [Energy that the box misses along $y$. The large box has $Y_"side" = #box-sizes.large.side$ mm.],

    [$P_"W"$ (meas03)],
    [Larger than the reference at the frequencies with radiation of the bunch on the mesh. The balance @E25-balance holds up to the free waves of the start and the gauge residual.],
    [@E25-band, @E25-balance.],

    [meas04 to meas06],
    [Second order at the frequencies without radiation of the bunch on the mesh, up to the error of the box, which does not fall with the mesh. At the other frequencies the error can be as large as the reference value. In meas06 the error of the box is largest at small $abs(k_y)$.],
    [As in E24 (@E24-expected). The Mur faces reflect a field that decays along their normal, and a wave that meets them nearly parallel, almost completely (@E25-box).],

    [$theta$ (meas07)], [Larger than $theta^"ref"$. The difference falls at second order.], [Dispersion of the Standard stencil in the dielectric.],
    [$P_"D" (a)\/P_"D" (3 "mm")$],
    [Follows the reference ratio. The difference falls at second order at the frequencies without radiation of the bunch on the mesh, up to the difference of the box errors of the two gaps.],
    [The dispersion of the mesh changes the decay of each wave in the vacuum by an amount that grows with $a$.],

    [$C$ (meas08)], [The size of the rounding error.], [@E25-amounts.],
    [$G$, $Gamma$ (meas08)],
    [Not zero at step 0. Decreasing during the waiting time, but not to the size of the rounding error.],
    [@E25-start, @E25-gauge-recurrence, a Mur update that does not keep the constraint.],

    [E25-L against E25], [$P_"D"$ changes by the error of the box, which is smaller in the large box.], [Reflection at the Mur faces.],
    [E25-W against E25], [$P_"D"$ changes as the reference changes.], [@E25-bunch-factor.],
    [$Delta_g$],
    [Decreases from gate to gate. For the waves within the frequency resolution of an $f_m$ it is smaller than the part of the transform that they cause.],
    [Free waves of the start (@E25-gates).],
  ),
  caption: [The expected behaviour of E25.],
) <E25-expected>

== Experiment E25 runs <E25-runs>
A pass takes $M$ steps (@E25-levels), and a run ends after the solve $#total-passes M$.

#figure(
  table(
    columns: 7,
    inset: 5pt,
    align: (left, left, right, right, right, right, left),
    stroke: 0.4pt,
    table.header([Input], [Case], [$a$ (mm)], [$p$], [Cells ($10^6$)], [Last step], [Video]),
    ..runs
      .map(run => (
        raw(input-name(run)),
        [#run.case],
        if run.gap == none [#run.gaps.map(str).join(", ")] else [#run.gap],
        [#run.p],
        [#million-cells(run.p, run.size)],
        [#last-step(run.p)],
        [#video-mark(run)],
      ))
      .flatten(),
  ),
  caption: [The runs of E25. "Video" marks the runs that also save the output for a video.],
) <E25-run-table>

The levels $p = 6$ and $p = 8$ need the merlin7 cluster.
During the implementation, the run `E25-a2-p2.yaml` shortened to one pass runs once on a GPU.
If the same shortened run takes at most 30 minutes on the CPU of the local machine, the two runs are compared.
This shows that the program runs on a GPU. It is not a measurement of E25.

== Experiment E25 saved output <E25-output>
Each run writes the following files. A gated value is that of one passage (@E25-passage), in SI units.
A control run writes only `energy.csv`, `residuals.csv`, `run.json` and the files of its video, because without the dielectric there is no transmitted field to compare.

#table(
  columns: (1fr, 4fr),
  inset: 6pt,
  align: left + top,
  stroke: 0.5pt,
  [`energy.csv`],
  [E25.meas01 to E25.meas03. One row per gate, frequency and quantity, with the columns `gate`, `gap_mm`, `m`, `f_Hz`, `quantity` and `J_per_m_per_Hz`.
    `quantity` is `dielectric`, `upward`, `sides` or `work`. A control run writes the rows of each gap of @E25-run-table.],
  [`probe.csv`],
  [E25.meas04. One row per gate, gap, frequency and component, with the columns `gate`, `gap_mm`, `m`, `component`, `x_mm`, `y_mm`, `z_mm`, `re` and `im`.
    `component` is `Ex`, `Ey`, `Ez`, `Hx`, `Hy` or `Hz`.],
  [`profile_x.csv`], [E25.meas05. The columns of `probe.csv` for the cells of the profile along $x$, with the components `Ex`, `Ez` and `Hy`.],
  [`profiles_y.bin`, \ `profiles_y_samples.csv`],
  [E25.meas06 and E25.meas07. `profiles_y.bin` holds the amplitudes $tilde(F)_(d,(i_q,j,k_0)+bold(delta)_d^F)$ of all cells of each profile along $y$ as 64-bit floating-point numbers, little-endian, as the array `[gate][gap][q][m][component][j][re, im]`,
    with the components `Ey`, `Ez` in V s/m and `Hy`, `Hz` in A s/m.
    `profiles_y_samples.csv` holds the sample place of each `[q][component][j]`, in millimeters.],
  [`residuals.csv`],
  [E25.meas08. One row per observation and residual, with the columns `step`, `quantity`, `time`, `r_max` and `r_2`, as `residuals.csv` of E24.],
  [`run.json`],
  [
    The configuration of the run, with the keys of the shared run record.
    Under `effective.units` the scales $L_0$ and $rho_0$, under `effective.bunch` the keys `gamma`, `sigma_perp`, `sigma_z`, `a` and `charge_C`,
    under `effective.passes` the keys `steps_per_pass` ($M$), `last_step` and `safety_factor` ($h_t\/h_"max"$),
    under `effective.gates` the first step and the number of steps $N$ of each gate,
    and under `effective.start` the key `integral_error`, the largest relative error estimate of the integrals of @E25-start-state.
    Every run except a control run also has the key `effective.interface_epsilon_x`, the relative face permittivity $epsilon_(x,bold(i)+bold(delta)_x^E)$ of @eq-O1VS-epsd at the sample of $E_x$ of the profile along $x$ on the interface (E25.meas05), as the solver uses it.
  ],
)

== Additional output for videos <E25-videos>
The runs marked in @E25-run-table save frames at step 0 and at every multiple of $floor(M\/#frames-per-pass)$ steps up to the end of pass #video-passes, so about #frames-per-pass frames per pass.
These passes hold the waiting time and the first gate. Later passes repeat the steady state.
$floor(M\/#frames-per-pass)$ is #video-levels.map(p => [#frame-stride(p) on $p = #p$]).join(" and ").
The frame of the solve $n$ holds $vb(B)^(n-1\/2)$, and the frame of step 0 holds $vb(B)^(-1\/2)$.
A frame holds only the components that the videos below show.
They are field components, not an energy density. The energy density is the square of the field, and it would show a field error of 1 % as $10^(-4)$.
- Layer $j_0$: $B_(y,bold(i)+bold(delta)_y^B)^(n-1\/2)$ for the cells $bold(i) = (i, j_0, k)$, at $y = h_y\/2$. It is a component of the TM field of $k_y = 0$.
- Layer $k_0$: $B_(x,bold(i)+bold(delta)_x^B)^(n-1\/2)$ and $B_(y,bold(i)+bold(delta)_y^B)^(n-1\/2)$ for the cells $bold(i) = (i, j, k_0)$, at $z = h_z$.

#table(
  columns: (1fr, 4fr),
  inset: 6pt,
  align: left + top,
  stroke: 0.5pt,
  [`video_xz.bin`, \ `video_xy.bin`],
  [32-bit floating-point numbers, little-endian, as the array `[frame][component][second index][first index]`, with $(k, i)$ for the layer $j_0$ in `video_xz.bin` and $(j, i)$ for the layer $k_0$ in `video_xy.bin`.],
  [`video_frames.csv`], [One row per frame with the columns `frame`, `step` and `time`.],
  [`run.json`], [Under `effective.video` the layers, the components, the cell counts, `frame_stride` ($floor(M\/#frames-per-pass)$) and `frame_count`.],
)
The layer $j_0$ has #rounded(video-gigabytes(4, "y"), digits: 2) GB per run on $p = 4$ and #rounded(video-gigabytes(2, "y"), digits: 2) GB on $p = 2$, and the layer $k_0$ has #rounded(video-gigabytes(2, "z"), digits: 2) GB on $p = 2$.

The videos are:
+ $B_y$ in the layer $j_0$ for $a = 2$ and 8 mm on $p = 4$: the formation of the radiation, the wave fronts in the dielectric and the wave from the Mur face in the dielectric.
+ The same for E25 minus E25-C at the same steps: the field that the dielectric adds.
  In the vacuum this is the reflected field.
  In the dielectric it is the transmitted field minus the field of the bunch in the vacuum, which is not small there (see the color range below).
+ $B_y$ of E25-C on $p = 2$ and $p = 4$: the radiation of the bunch on the mesh without the dielectric.
+ $B_x$ and $B_y$ in the layer $k_0$ for $a = 8$ mm on $p = 2$: the spread of the radiation along $y$ and the Mur faces along $y$.

The colors of each video show a signed range of values that does not change during the video.
For each component the limit of the range is the largest absolute value of that component in the cells with $x < 0$ over all frames of the video.
Near the bunch the field is larger, and the colors saturate there.
With a limit from the field of the bunch, the radiation in the dielectric would be faint, because the field of the bunch falls about as the inverse of the distance from the track (estimate for a line of charge).

== Experiment E25 reference files <E25-reference-files>
One script in the folder of E25 calls `chdr_1d.py` with the parameters of each gap and writes the reference beside the runs.
It reads the sample places from the files of the run, so that every reference value has the place of its sample.
- `spectrum.csv` of `chdr_1d.py` at the four frequencies $f_m$, and `parameters.json`.
- `spectrum.csv` of `chdr_1d.py` at 200 frequencies from 1 to 40 GHz with equal ratios (the options `--fmin-ghz`, `--fmax-ghz` and `--points`), for the reference curves of the energy.
- `reconstructFields` times $b(f_m)$ at the places of the probe, the profile along $x$ and the profiles along $y$, in the formats of `probe.csv`, `profile_x.csv` and `profiles_y.bin`.
- `reconstructFields` times $b(f_m)$ at 400 equally spaced values of $x$ between the two ends of the profile along $x$, at the $y$ and $z$ of the samples of each component, for the reference curves of the field.
- `solveMode` at the wavenumbers $k_y$ of E25.meas06.
- `spectralRadiation` times $b(f_m)^2$ at the four frequencies $f_m$ for the gaps from 2 to 8 mm in steps of 0.25 mm, for the reference curves of the gap.

== Experiment E25 analysis <E25-analysis>
The observed order between two successive levels $p < p'$ is $ln(op("err")(p)\/op("err")(p'))\/ln(p'\/p)$, with the error $op("err")(p)$ of the level $p$.
It is not defined if one of the two errors is zero, and the tables then say so.
- *Energy (E25.meas01 to E25.meas03).* $P_"D"$ and $P_"W"$ of each level as markers at the four $f_m$, over the reference curve from 1 to 40 GHz, on logarithmic axes as the middle panel of `spectra.png` of `chdr_1d.py`, for each gap. A table with the relative errors and the observed orders of $P_"D"$ and $P_"W"$.
  $P_"U"$, $P_"side"$ and $P_"D"$ of E25-C relative to $P_"D"$ of E25. The remainder of @E25-balance relative to $P_"W"$.
  The analysis does not subtract $P_"D"$ of E25-C from $P_"D"$ of E25, because the energy of the difference of two fields contains their cross term.
- *Gaps.* $P_"D"$ against $a$ for each frequency, as markers for each level over the reference curve from 2 to 8 mm, on a logarithmic axis. $P_"D" (a)\/P_"D" (3 "mm")$ against the reference ratio, for each level and frequency.
- *Field (E25.meas04 and E25.meas05).* The errors of the probe for each level and frequency, and for each component $X$ the error $op("err")^"amp" (X) = abs(X\/X^"ref") - 1$ of the amplitude and the error $op("err")^"ph" (X) = arg(X\/X^"ref")$ of the phase, as $e_F^"amp"$ and $e_F^"ph"$ of @E24-plane-errors. The real and imaginary parts of $tilde(E)_x$, $tilde(E)_z$ and $Z_0 tilde(H)_y$ on the profile along $x$, as markers for each level, over the reference curve, with the dielectric shaded as in `field_profile.png` of `chdr_1d.py`, for each frequency and the gaps 3 and 8 mm.
- *Wave fronts (E25.meas05).* @E25-profile-plane over $x$ and one period along $z$, for each frequency and the gaps 3 and 8 mm, on $p = 4$ and $p = 8$, beside the same image of the reference.
- *Cross section (E25.meas06).* The norm of the four amplitudes of the cell $bold(i) = (i_q, j, k_0)$ of the profile $q$ along $y$,
  $
    eta_(q,j) =(abs(tilde(E)_(y,bold(i)+bold(delta)_y^E))^2 + abs(tilde(E)_(z,bold(i)+bold(delta)_z^E))^2 + Z_0^2 abs(tilde(H)_(y,bold(i)+bold(delta)_y^H))^2 + Z_0^2 abs(tilde(H)_(z,bold(i)+bold(delta)_z^H))^2)^(1\/2),
  $
  as an image over $x$ and $y$, for each frequency and the gaps 3 and 8 mm, on $p = 4$ and $p = 8$.
  Beside it the same image of the reference and the image of the error, the same norm of the differences to the four reference amplitudes, relative to the largest $eta^"ref"$ of the image.
  The four places in a cell differ by half a cell, which the image does not resolve.
  The image shows where the radiation goes in the dielectric, and where the mesh fails.
- *Waves (E25.meas06 and E25.meas07).* $T_"TE"$ and $T_"TM"$ against $k_y$ with the reference, and their errors.
  The reference with and without the window along $y$ (`solveMode`). A table with $theta - theta^"ref"$ and $theta^"ref" - theta_"c"$.
- *Box and bunch width.* The relative change of $P_"D"$ and $P_"W"$ between E25-L and E25, and between E25-W and E25, next to the change of the reference.
- *Residuals (E25.meas08).* $r_max$ and $r_2$ of $G$ and $Gamma$ against the time in passes, for each level. The largest values during the gates.
- *Steadiness.* The largest $Delta_g$ of each quantity in each run.

== Experiment E25 focus of the report <E25-report-focus>
The report answers the question of the introduction with four figures and two tables.
It uses the gap $a = 3$ mm and the frequency $f_2$ where a figure does not need all gaps or all frequencies.
$f_2$ is near the 16 GHz of the coherent radiation in the project setup document (section 2.2) and of `field_profile.png` of `chdr_1d.py`.
The order follows `1d/README.md`, "Validation and comparison with the 3D solver": the complex field before the energy.
+ *Radiation.* The wave fronts of @E25-profile-plane on $p = 8$ beside those of the reference, with a line at the Cherenkov angle $theta_"c"$.
+ *Field.* The profile along $x$ as in `field_profile.png`, with the markers of all levels. The real and the imaginary part show the amplitude and the phase.
+ *Spectrum.* $P_"D"$ over the reference curve as in the middle panel of `spectra.png`, one panel for each gap. This is the main result.
+ *Gap, polarization and angle.* One figure with three panels: $P_"D"$ against $a$, $T_"TE"$ and $T_"TM"$ against $k_y$, and $theta - theta^"ref"$ against $p$.
+ *Errors.* One table with a row for each compared quantity: $P_"D"$, $P_"W"$, $tilde(vb(E))$ and $tilde(vb(H))$ of the probe, the profile along $x$, $T_"TE"$, $T_"TM"$, $theta$ at $k_y = 0$ and $P_"D" (8 "mm")\/P_"D" (3 "mm")$.
  Its columns are the error on $p = 8$ and the observed order between $p = 6$ and $p = 8$, for each $f_m$.
  For the profile along $x$ and for $T_"TE"$ and $T_"TM"$ the table gives the largest error over $x$ or $k_y$.
+ *Limits.* One table of what limits these errors: $P_"D"$ of E25-C, $P_"U"$ and $P_"side"$ relative to $P_"D"$, the changes in E25-L and E25-W, the remainder of @E25-balance, the largest $r_max$ of $G$ and $Gamma$ during the gates, and the largest $Delta_g$.

The figures mark the values at the frequencies with radiation of the bunch on the mesh (last column of @E25-levels) with open markers. There the mesh makes an error also without the dielectric.
The text says for each figure and table whether the error falls at second order, at which level and frequency it stops falling, and which entry of the table of the limits explains this.
It does not repeat the numbers of the tables.
All other results of @E25-analysis go to an appendix: the other gaps and frequencies, the cross sections, the residuals against the time and the videos.

== What E25 does not test <E25-not-tested>
- The interface between the bunch and the dielectric is planar and infinite along $z$. E25 has no finite radiator, no edge and no corner of a dielectric.
- The bunch is a rigid smooth density. Particles, their deposition and their motion in the field are not tested.
- The bunch passes the dielectric for ever. No bunch enters or leaves the box.
- The dielectric starts at $t = 0$ in the field of the bunch. E25 does not test a start that satisfies the identities of the dielectric.
- E25 refines the time step together with the cells, at the same $h_t\/h_"max"$ near #safety-factor (@E25-levels). It does not separate the error of the time step from the error of the cells.
- E25 has one kinetic energy, one bunch length, one permittivity without loss that does not depend on the frequency, the Standard stencil and a track parallel to a mesh axis.
- A share of #rounded(dielectric-share(2, sigma-perp) * 1e5, digits: 1) $times 10^(-5)$ of the charge lies in the dielectric at $a = 2$ mm, and the reference does not include it.
- The box does not resolve the waves with $abs(k_y) < pi\/(#box-sizes.standard.half-y "mm")$. Their share of the energy is part of the error of the box.
