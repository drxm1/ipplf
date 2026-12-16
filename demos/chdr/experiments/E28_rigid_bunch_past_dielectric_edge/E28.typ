#import "../../docs/manual/preamble.typ": *
#import "@preview/cetz:0.3.4": canvas, draw

// The numbers of this specification. Lengths are in millimeters, and c_vac = 1 in the formulas.
#let rounded(value, digits: 2) = str(calc.round(value, digits: digits))
#let light-speed = 299792458 // m/s
#let kinetic-energy-mev = 60
#let rest-energy-mev = 0.51099895069 // m_e c^2, as in E25
#let gamma-beam = 1 + kinetic-energy-mev / rest-energy-mev
#let beta-beam = calc.sqrt(1 - 1 / calc.pow(gamma-beam, 2))
#let epsilon-r = 2.13
#let refractive-index = calc.sqrt(epsilon-r)
#let cos-cherenkov = 1 / (refractive-index * beta-beam)
#let sin-cherenkov = calc.sqrt(1 - calc.pow(cos-cherenkov, 2))
#let tan-cherenkov = sin-cherenkov / cos-cherenkov
#let cherenkov-angle = calc.acos(cos-cherenkov).deg()
#let sigma-z = 3
#let sigma-perp = 0.5
#let gap = 3 // a
#let entry-z = 24 // z_M, the plane of the entry interface
#let beside-length = 36 // L_d, the length of the track beside the dielectric at the end of the run
#let end-z = entry-z + beside-length // z_T, the center of the bunch at the end of the run
#let end-time = end-z / beta-beam // T
#let window-inner = 6 * sigma-z // W = 1 up to here
#let window-outer = 24 // W = 0 from here on
#let start-period = 48 // P
#let highest-start-index = int(calc.floor(calc.sqrt(2 * calc.ln(1e20)) / sigma-z * start-period / (2 * calc.pi)))
#let box-x = (-84, 80)
#let box-y = (-64, 64)
#let box-z = (-window-outer - 1, end-z + 6 * sigma-z) // 1 mm behind the window, so that the Mur face behind starts with zeros
#let large-margin = 32 // E28-L: each Mur face along x and y lies this much farther out
#let compared-x = (-20, gap + 12)
#let compared-z = (entry-z - 12, end-z + 3 * sigma-z)
#let interface-strip = 1 // E_x and E_z are not compared closer than this to a dielectric interface
#let track-strip = 4 * sigma-perp // no component is compared closer than this to the track
#let fit-depths = (2, 6) // the cell layers of the front angle
#let levels = (2, 4, 6) // p, the number of cells per millimeter along x and y
#let safety-factor = 0.99
#let residual-stride = 25 // residuals after every solve that is a multiple of residual-stride * p
#let frame-stride = 2 // frames after every solve that is a multiple of frame-stride * p
// Whole cell layers that are saved at T with all six field components, given by the plane of their lower cell faces.
#let plane-y = (0, 4, 8, 16, 32)
#let plane-x = (-8, -2, 1)
#let plane-z = (36, 48, 60)
#let whole-box-levels = (2, 4) // levels that also save the whole box at T
#let meep-levels = (4, 8) // r, the number of cells per millimeter of Meep
#let meep-courant-bound = 0.57 // below the stability limit 1/sqrt(3) of the Yee scheme with cubic cells
#let meep-pml = 4
#let meep-bytes-per-cell = 125
// Derived numbers.
#let h-x(p) = 1 / p
#let h-z(p) = 1 / (2 * p)
#let stability-bound(p) = h-x(p) / calc.sqrt(6) // (h_x^-2 + h_y^-2 + h_z^-2)^(-1/2)
#let last-step(p) = int(calc.ceil(end-time / (safety-factor * stability-bound(p)) + 0.5)) // M
#let time-step(p) = end-time / (last-step(p) - 0.5)
#let effective-safety(p) = time-step(p) / stability-bound(p)
#let extent(pair) = pair.at(1) - pair.at(0)
#let cell-counts(p, margin) = (
  int((extent(box-x) + 2 * margin) * p),
  int((extent(box-y) + 2 * margin) * p),
  int(extent(box-z) * 2 * p),
)
#let million-cells(p, margin) = rounded(cell-counts(p, margin).product() / 1e6, digits: 0)
// Size of the saved cell layers (six components, 4 bytes each) and of the whole box (8 bytes each).
#let plane-megabytes(p) = {
  let (nx, ny, nz) = cell-counts(p, 0)
  (plane-y.len() * nx * nz + plane-x.len() * ny * nz + plane-z.len() * nx * ny) * 6 * 4 / 1e6
}
#let whole-box-gigabytes(p) = cell-counts(p, 0).product() * 6 * 8 / 1e9
// The smallest distance of a compared sample from a Mur face along x or y.
#let face-distance = calc.min(box-x.at(1) - compared-x.at(1), compared-x.at(0) - box-x.at(0), box-y.at(1) - 0.5)
// The time at which the potentials of the start reach the Mur face ahead, and how far a disturbance returns from it.
#let ahead-arrival = box-z.at(1) - window-outer
#let ahead-return = end-time - ahead-arrival
#let entry-front-z = entry-z + beside-length * cos-cherenkov // front of the wave through the entry interface at T
#let edge-radius = beside-length * cos-cherenkov // radius of the edge wave in the dielectric at T
#let tangent-point = (entry-z + edge-radius * cos-cherenkov, -edge-radius * sin-cherenkov) // (z, x)
#let crossing-depth = beside-length * (1 - cos-cherenkov) / tan-cherenkov
#let meep-steps(r) = int(calc.ceil(end-time * r / meep-courant-bound)) // N
#let meep-courant(r) = end-time * r / meep-steps(r)
#let meep-cell-counts(r) = (
  int((extent(box-x) + 2 * meep-pml) * r),
  int((box-y.at(1) + meep-pml) * r),
  int((extent(box-z) + 2 * meep-pml) * r),
)
#let meep-cells(r) = meep-cell-counts(r).product()
#let meep-gigabytes(r) = meep-cells(r) * meep-bytes-per-cell / 1e9
#let runs = levels.map(p => (case: "E28", p: p, margin: 0)) + ((case: "E28-L", p: 2, margin: large-margin),)
#let input-name(run) = "E28" + (if run.margin > 0 { "-large" } else { "" }) + "-p" + str(run.p) + ".yaml"

// Sketches in the plane y = 0, horizontal axis z, vertical axis x. One canvas unit is one millimeter.
#let sketch-label(body) = text(size: 7pt, body)
#let dielectric-grey = luma(88%)
#let bunch-grey = luma(45%)
#let mur-red = rgb("a33a2a")
#let window-blue = rgb("1f5a8a")
#let front-green = rgb("2f6f2f")
#let window-stroke = (paint: window-blue, thickness: 0.9pt, dash: "dashed")
// The whole box to scale, at t = 0 and at t = T.
#let sketch-box = canvas(length: 0.255mm, {
  import draw: *
  let (x-low, x-high) = box-x
  let (z-low, z-high) = box-z
  rect((entry-z, x-low), (z-high, 0), fill: dielectric-grey, stroke: none)
  line((entry-z, x-low), (entry-z, 0), (z-high, 0), stroke: 0.7pt + black)
  line((z-low, gap), (z-high, gap), stroke: (paint: black, thickness: 0.3pt, dash: "dotted"))
  rect((compared-z.at(0), compared-x.at(0)), (compared-z.at(1), compared-x.at(1)), stroke: window-stroke)
  circle((0, gap), radius: (2 * sigma-z, 3.5), fill: bunch-grey, stroke: none)
  circle((end-z, gap), radius: (2 * sigma-z, 3.5), fill: none, stroke: 0.6pt + bunch-grey)
  line((-14, 27), (6, 27), stroke: 0.5pt + black, mark: (end: ">", fill: black))
  content((-4, 37), sketch-label[$beta$])
  rect((z-low, x-low), (z-high, x-high), stroke: 1.3pt + mur-red)
  content((-6, gap - 16), sketch-label[$t = 0$])
  content((end-z, 29), sketch-label[$t = T$])
  content((51, -52), sketch-label[dielectric])
  content((0, -52), sketch-label[vacuum])
  content((27, x-high - 14), sketch-label[vacuum])
  content((27, x-high + 10), text(fill: mur-red, sketch-label[six Mur faces]))
  for (z, label) in ((z-low, $#z-low$), (0, $0$), (entry-z, $z_"M"$), (end-z, $z_T$), (z-high, $#z-high$)) {
    content((z, x-low - 10), sketch-label(label))
  }
  for (x, label) in ((x-low, $#x-low$), (0, $0$), (x-high, $#x-high$)) {
    content((z-low - 5, x), anchor: "east", sketch-label(label))
  }
  content((z-low - 5, x-high - 24), anchor: "east", sketch-label[$x$])
})
// The compared window to scale at t = T, with the three fronts in the dielectric.
#let sketch-window = canvas(length: 1.18mm, {
  import draw: *
  let (x-low, x-high) = compared-x
  let (z-low, z-high) = compared-z
  let (tangent-z, tangent-x) = tangent-point
  rect((entry-z, x-low), (z-high, 0), fill: dielectric-grey, stroke: none)
  rect((entry-z, -fit-depths.at(1)), (z-high, -fit-depths.at(0)), fill: luma(78%), stroke: none)
  line((entry-z, x-low), (entry-z, 0), (z-high, 0), stroke: 0.8pt + black)
  circle((end-z, gap), radius: (2 * sigma-z, 2 * sigma-perp), fill: bunch-grey, stroke: none)
  line((end-z, 0), (tangent-z, tangent-x), stroke: 1.5pt + front-green)
  arc((entry-z, 0), start: -54deg, stop: 0deg, radius: edge-radius, anchor: "origin", stroke: (
    paint: black,
    thickness: 0.8pt,
    dash: "dotted",
  ))
  line((entry-front-z, x-low), (entry-front-z, 0), stroke: (paint: black, thickness: 0.8pt, dash: "dashed"))
  let (foot-z, foot-x) = (end-z - 9.5 * sin-cherenkov, -9.5 * cos-cherenkov)
  line((foot-z, foot-x), (foot-z + 7 * cos-cherenkov, foot-x - 7 * sin-cherenkov), stroke: 0.6pt + front-green, mark: (
    end: ">",
    fill: front-green,
  ))
  line((foot-z, foot-x), (foot-z + 6.5, foot-x), stroke: (paint: front-green, thickness: 0.4pt, dash: "dotted"))
  content((foot-z + 5.6, foot-x - 2.2), text(fill: front-green, sketch-label[$theta_"c"$]))
  rect((z-low, x-low), (z-high, x-high), stroke: window-stroke)
  content((end-z, gap + 3), sketch-label[bunch])
  content((entry-z + 0.8, -4), anchor: "west", sketch-label[cell layers of E28.meas02])
  content((z-high - 0.6, foot-x - 7.2), anchor: "east", text(fill: front-green, sketch-label[Cherenkov front]))
  content((entry-front-z + 0.6, x-low + 2.4), anchor: "west", sketch-label[wave through the \ entry interface])
  content((entry-z + 9.5, -14.5), sketch-label[edge \ wave])
  content((entry-z - 0.8, -10), anchor: "east", sketch-label[entry \ interface])
  content((z-low + 0.8, x-high - 1.7), anchor: "west", sketch-label[vacuum])
  for (z, label) in (
    (z-low, $#z-low$),
    (entry-z, $z_"M"$),
    (entry-front-z, $#rounded(entry-front-z, digits: 1)$),
    (end-z, $z_T$),
    (z-high, $#z-high$),
  ) {
    content((z, x-low - 2.2), sketch-label(label))
  }
  content((0.5 * (entry-z + entry-front-z), x-low - 2.2), sketch-label[$z$ (mm)])
  for (x, label) in ((x-low, $#x-low$), (0, $0$), (gap, $a$), (x-high, $#x-high$)) {
    content((z-high + 0.8, x), anchor: "west", sketch-label(label))
  }
})

= Experiment E28 detailed specs <experiment-e28>

E28 is the first experiment in which a dielectric begins beside the track of the bunch.
The rigid bunch of E25 now starts in the vacuum of a box with six Mur faces and moves along $+z$.
From the plane $z = z_"M"$ on, a dielectric lies beside its track, and the run ends before the bunch reaches the Mur face ahead of it.
E28 answers two questions.
+ *Field.* Does the field at the end of the run agree with the field of a second program, Meep @oskooi2010meep, for the same bunch and the same start?
+ *Cherenkov radiation.* Does a wave front form in the dielectric beside the track, and does it have the Cherenkov angle $theta_"c"$ of E25 (@E25-cutoff)?
The diffraction by the edge of a dielectric has no known closed solution (Kunz and Assier, arXiv:2112.03173v2, Section 1, library key `kunz2022PenetrableWedgeRevisited`), so the reference for the field is a program.
E28 has one gap, three levels and the Standard stencil.

== Experiment E28 bunch, dielectric and box <E28-setup>
The bunch, the gap $a = #gap$ mm, $epsilon_r = #epsilon-r$, the coordinates and the units are those of the main case of E25 (@E25-setup, @E25-bunch):
the track is the line $(x, y) = (a, 0)$, the center of the bunch is at $z = beta t$, and a time is the distance in millimeters that light travels in it.
The dielectric fills $x <= 0$, $z >= z_"M"$.
It has two interfaces with the vacuum: the _interface beside the track_, $x = 0$ with $z >= z_"M"$, and the _entry interface_, $z = z_"M"$ with $x <= 0$.
They meet in the _edge_, the line $(x, z) = (0, z_"M")$ along $y$. Both interfaces are planes of cell faces on every level.
With the bunch of E25 the radiation is in the GHz range, as the project setup document states (section 2.2), and $epsilon_r$ is that of the setup document, of E25 and of `chdr_1d.py`.

The dielectric begins at $z_"M" = #entry-z$ mm. The bunch then moves $L_"d" = #beside-length$ mm beside it until the run ends at $T = (z_"M" + L_"d")\/beta = #rounded(end-time, digits: 4)$ mm (#rounded(end-time * 1e-3 / light-speed * 1e12, digits: 1) ps),
when its center is at $z_T = #end-z$ mm, $6 sigma_z$ before the Mur face ahead.
The box is $#box-x.at(0) <= x <= #box-x.at(1)$, $abs(y) <= #box-y.at(1)$ and $#box-z.at(0) <= z <= #box-z.at(1)$ mm (@E28-sketch).

#figure(
  grid(columns: 2, column-gutter: 8mm, align: bottom, sketch-box, sketch-window),
  caption: [The plane $y = 0$ of E28, to scale. Left: the box with the bunch at $t = 0$ and at $t = T$ (ellipses, wider than the bunch) and the compared window of E28.meas01 (dashed).
    Right: this window at $t = T$ with the three fronts of @E28-waves.],
) <E28-sketch>

*The Mur faces do not act on the result.*
Every compared sample is at least #rounded(face-distance, digits: 1) mm from the four Mur faces along $x$ and $y$, and the run ends at $T = #rounded(end-time, digits: 1)$ mm.
A smooth disturbance travels with the group speed, which is at most one for every wave of the Standard stencil with $h_t <= h_"max"$
(deduction: differentiate the dispersion relation @fallahi2020mithra20fullwavesimulation[§3.1, Eq. (3.17)] and apply the Cauchy–Schwarz inequality to its sum).
The Mur face behind the bunch starts with zero potentials (@E28-start), and a wave from the dielectric cannot return from it before $T$.
The potentials reach the Mur face ahead at $t = #ahead-arrival$ mm, and a disturbance from there ends #rounded(box-z.at(1) - ahead-return - compared-z.at(1), digits: 0) mm outside the compared window at $T$.
The compared field is therefore that of an unbounded space, whatever open faces a program has.
The run E28-L checks this with Mur faces that are #large-margin mm farther away along $x$ and $y$. Its numbers should differ far less than those of two levels.

== Experiment E28 mesh, time step and runs <E28-runs>
The cells are those of E25: $h_x = h_y = 1\/p$ mm and $h_z = h_x\/2$, so a level has $p$ cells per millimeter across the track and $2 p$ along it.
The time step is $h_t = T\/(M - 1\/2)$, where $M$ is the smallest integer with $h_t <= #safety-factor thin h_"max"$, and $h_"max"$ is the stability bound of E25 (@E25-levels).
The R2 fields after the last solve $M$ then have the time $t_(M-1\/2) = T$ exactly, on every level.
The solver configuration is that of E25 (@E25-solver-configuration), with the second-order Mur faces also along $z$.
The source is that of @E25-amounts for one bunch: the copy $l = 0$, without the two terms that remove the mean.

#figure(
  table(
    columns: 6,
    inset: 4pt,
    align: (left, left, center, center, right, right),
    stroke: 0.4pt,
    table.header([Run], [Program], [Cells per mm \ along $x$, $y$, $z$], [$N_x times N_y times N_z$ (cells in $10^6$)], [Steps to $T$], [$h_t\/h_"max"$]),
    ..runs
      .map(run => (
        raw(input-name(run)),
        [solver, #run.case],
        [#run.p, #run.p, #(2 * run.p)],
        [#cell-counts(run.p, run.margin).map(str).join($times$) (#million-cells(run.p, run.margin))],
        [#last-step(run.p)],
        [#rounded(effective-safety(run.p), digits: 4)],
      ))
      .flatten(),
    ..meep-levels
      .map(r => (
        [$r = #r$],
        [Meep],
        [#r, #r, #r],
        [#meep-cell-counts(r).map(str).join($times$) (#rounded(meep-cell-counts(r).product() / 1e6, digits: 0))],
        [#meep-steps(r)],
        [#rounded(meep-courant(r) * calc.sqrt(3), digits: 4)],
      ))
      .flatten(),
  ),
  caption: [The runs of E28. $p$ is the number of cells per millimeter along $x$ and $y$, and the solver has $2 p$ along $z$. Meep has $r$ in every direction (@E28-meep), and its cell counts are those of half the box with its layer, because of the mirror symmetry.
    For the solver the steps are $M$. For Meep they are $N$, and $h_"max"$ is its stability limit, $h_t\/h_"max" = sqrt(3) thin S$.
    E28-L has the box $#(box-x.at(0) - large-margin) <= x <= #(box-x.at(1) + large-margin)$, $abs(y) <= #(box-y.at(1) + large-margin)$ mm. The level $p = #levels.last()$ and Meep with $r = #meep-levels.last()$ need the merlin7 cluster.],
) <E28-run-table>

== Experiment E28 start <E28-start>
The start is the steady state of the mesh in the vacuum for one bunch, as in E25 (@E25-start).
The bunch starts $z_"M" = 8 sigma_z$ before the dielectric, so no cell of the dielectric needs a response at the start, and the run needs no waiting time.
E28 changes @E25-start-state in three places.
+ *Wavenumbers along $z$.* The run has one bunch, and the sum over $m$ is only the way to compute its state: $k_z = 2 pi m\/P$ with $P = #start-period$ mm in place of $L_z$, also in $hat(rho)_m$ and $hat(J)_m$, for $m <= #highest-start-index$. Such a sum is the state of a row of copies of the bunch with the spacing $P$. The window removes all copies except the bunch itself, and $P$ appears nowhere else in E28.
+ *Mean along $z$.* The box is not periodic along $z$, so E28 keeps the term $m = 0$. It enters once, with $hat(rho)_0 = Q\/(h_x h_y P)$ and $hat(J)_0 = beta hat(rho)_0$.
  Its integrand grows as $abs(k_y)^(-1)$ at $k_y = 0$. E28 therefore replaces $e^(i k_y y_j) cal(G)_(i-i')$ by $e^(i k_y y_j) cal(G)_(i-i') - cal(G)_0$ in this term.
  The term is then finite, and it differs from the potentials of the mean only by a constant $c$ in $phi$ and $beta c$ in $A_z$ (deduction).
  The window below makes them $c W$ and $beta c W$. Where $W = 1$ they change no field and no residual.
  Where $W$ falls they add $-c W'\/gamma^2$ to $E_z$ and $-c W''\/gamma^2$ to the residual of Gauss's law (deduction: $E_z = -partial_z phi - partial_t A_z$).
+ *Window.* Each value is multiplied by $W(zeta)$, with $zeta = z - beta t$ of its place and its time: $W = 1$ for $abs(zeta) <= #window-inner$ mm, $W = cos^2 (pi (abs(zeta) - #window-inner "mm")\/(#(2 * (window-outer - window-inner)) "mm"))$ for $#window-inner "mm" < abs(zeta) < #window-outer "mm"$, and $W = 0$ beyond.

The window is necessary because the potentials fall more slowly than the fields.
Ahead of the bunch and behind it $phi$ and $A_z = beta phi$ fall with the inverse of the distance, and their two terms in $E_z$ cancel up to the factor $gamma^(-2)$ (@E24-reference-fields).
Vacuum potentials in a cell of the dielectric violate its gauge condition (@E25-start-residuals), and E28 has no waiting time in which the result could leave the box.
With the window, all cells of the dielectric and the three outermost cell layers at the two Mur faces along $z$ start with potentials that are exactly zero, and nothing changes inside $abs(zeta) <= 6 sigma_z$.
The price is a residual of Gauss's law where $W$ falls:
a potential $W phi$ that moves with the bunch belongs to the charge density $rho - gamma^(-2) (2 W' partial_zeta phi + W'' phi)$
(deduction: apply the wave operator for a function of $z - beta t$, $nabla_perp^2 + gamma^(-2) partial_zeta^2$, to $W phi$).
The second term is not in the source. It carries the factor $gamma^(-2) = #rounded(1e5 / calc.pow(gamma-beam, 2), digits: 2) times 10^(-5)$ (E28.meas03).

== Experiment E28 waves in the dielectric <E28-waves>
Three fronts follow from the two speeds $beta$ and $1\/sqrt(epsilon_r)$ (deduction, @E28-sketch).
+ *Cherenkov front.* The field of the bunch passes every point of the interface beside the track with the speed $beta > 1\/sqrt(epsilon_r)$. The transmitted waves have the common front $z = beta t + x tan theta_"c"$, a straight line in the plane $y = 0$ whose normal has the angle $theta_"c" = #rounded(cherenkov-angle, digits: 2)$ degrees to the track. This is the Cherenkov diffraction radiation of E25. At $t = T$ the front is $L_"d" sin theta_"c" = #rounded(beside-length * sin-cherenkov, digits: 1)$ mm long and ends at the depth #rounded(-tangent-point.at(1), digits: 1) mm, where it touches the front of the edge wave.
+ *Wave through the entry interface.* The field of the bunch below the plane $x = 0$ enters through the entry interface and moves along $z$ with the speed $1\/sqrt(epsilon_r)$. At $t = T$ its front is the plane $z = z_"M" + L_"d" cos theta_"c" = #rounded(entry-front-z, digits: 1)$ mm, which crosses the Cherenkov front at the depth #rounded(crossing-depth, digits: 1) mm. It has no $E_z$.
+ *Edge wave.* The edge radiates a cylindrical wave into the dielectric and into the vacuum. In the dielectric its front has the radius $L_"d" cos theta_"c"$ at $t = T$. This is diffraction radiation: a charge that passes a body of finite permittivity radiates by the diffraction and by the Cherenkov mechanism (Karlovets, arXiv:1012.5001v2, abstract, library key `karlovets2011SharpBoundaries`). The bunch stays in the vacuum, so there is no transition radiation.

== Experiment E28 Meep run <E28-meep>
Meep advances $vb(E)$ and $vb(H)$ on a Yee grid of cubic cells @oskooi2010meep[Section 2]. It shares no code with the solver and differs from it in its unknowns, its cells and its open faces.
The Meep script lies in the folder of E28.
- *Units, box and dielectric.* The unit of length is 1 mm. With $c = epsilon_0 = mu_0 = 1$ of Meep @oskooi2010meep[Section 1] these are the normalized units of the solver (@units), so the comparison needs no factor. The box is that of @E28-setup with a perfectly matched layer of #meep-pml mm outside every face and with the mirror symmetry in $y$. The dielectric continues through the layer and has Meep's subpixel smoothing @oskooi2010meep[Section 3].
- *Levels.* $r = #meep-levels.map(str).join(" and ")$ cubic cells per millimeter. The Courant factor is $S = T r\/N$ with $N = ceil(T r\/#meep-courant-bound)$, so that the step $N$ has the time $T$. $S$ is then #meep-levels.map(r => rounded(meep-courant(r), digits: 4)).join(" and "), just below the limit $1\/sqrt(3)$ that the documentation of Meep gives for stability in three dimensions (parameter `Courant`, default 0.5). Meep thus gets its largest safe step, as the solver does. The level $r = #meep-levels.last()$ is the reference (about #rounded(meep-gigabytes(meep-levels.last()), digits: 0) GB of memory, #rounded(meep-gigabytes(meep-levels.first()), digits: 0) GB for $r = #meep-levels.first()$).
- *Source.* Meep has no charge density. Each plane $z_k$ of $E_z$ samples gets one current source with the profile $exp(-((x - a)^2 + y^2)\/(2 sigma_perp^2))\/(2 pi sigma_perp^2)$ and the time function $beta Q lambda(z_k - beta t)\/r$ (`CustomSource`), where $lambda$ is the Gaussian of the width $sigma_z$ with the unit integral and $1\/r$ is the thickness of the layer of one plane. The moving charge of @oskooi2010meep[Section 3, Fig. 5] is a current of this kind.
- *Start.* The script writes $vb(D)$ at $t = 0$ and $vb(B)$ at $t = -S\/(2 r)$ with `initialize_field`, because Meep stores $vb(H)$ half a step before $vb(E)$ @oskooi2010meep[Section 3]. The values are the continuum field of the bunch (@E24-reference-fields) times $W$ of @E28-start, with the potential of one bunch in the unbounded vacuum,
  $
    phi(x, y, zeta) = Q integral_0^oo g_(sigma_perp^2 + 2 s)(x - a) thin g_(sigma_perp^2 + 2 s)(y) thin g_(sigma_z^2 + 2 s\/gamma^2)(zeta) dd(s), quad
    g_v (u) = e^(-u^2\/(2 v))/sqrt(2 pi v)
  $ <E28-continuum-potential>
  (deduction: write the factor $(k_x^2 + k_y^2 + k_z^2\/gamma^2)^(-1)$ of @E24-bunch-and-box as $integral_0^oo e^(-s (k_x^2 + k_y^2 + k_z^2\/gamma^2)) dd(s)$ and transform each Gaussian back).
  The solver starts in the steady state of its mesh, so the two starts differ by terms of the second order in the cell widths.
  Where $W$ falls they also differ in $E_z$: the potentials $W (phi + c)$ of the solver give $W E_z - W' (phi + c)\/gamma^2$ (deduction, @E28-start).
- *Output.* At the step $N$, with $vb(H)$ synchronized to the time of $vb(E)$ @oskooi2010meep[Section 3], the script reads the sample places of `snapshot.csv` of each run of @E28-run-table and writes $E_x$, $E_z$ and $H_y$ at these places (`get_field_point`, which interpolates linearly between the Yee points).

== Experiment E28 measurements <E28-measurements>

=== E28.meas01: Field at the end against Meep
$j_0$ is the cell layer with $0 < y < h_y$, as in E25. In it $E_x$, $E_z$ and $B_y$, the components that are even in $y$, lie at $y = h_y\/2$.
The compared window holds the samples $E_(x,bold(i)+bold(delta)_x^E)^(M-1\/2)$, $E_(z,bold(i)+bold(delta)_z^E)^(M-1\/2)$ and $B_(y,bold(i)+bold(delta)_y^B)^(M-1\/2)$ of the cells $bold(i) = (i, j_0, k)$ whose places have
$#compared-x.at(0) <= x <= a + #(compared-x.at(1) - gap)$ mm and $z_"M" - #(entry-z - compared-z.at(0)) <= z <= z_T + #(compared-z.at(1) - end-z)$ mm.
The program writes them after the solve $M$.
The cells of Meep are cubes and those of the solver are not, so the samples of the two programs cannot lie at the same places.
$F^"Meep"$ is therefore the value that Meep with $r = #meep-levels.last()$ interpolates linearly to the place of the sample $F$ (@E28-meep). Both values have the time $T$.
For a set $cal(S)$ of samples of one component $F$,
$
  op("err")_F (cal(S)) = sqrt((sum_(cal(S)) (F - F^"Meep")^2) / (sum_(cal(S)) (F^"Meep")^2)), quad
  op("err")_F^max (cal(S)) = (max_(cal(S)) abs(F - F^"Meep")) / (max_(cal(S)) abs(F^"Meep")).
$ <E28-field-error>
The two sets are $cal(S)_"D"$, the samples with $x < 0$ and $z > z_"M"$, and $cal(S)_"V"$, the other samples without those with $abs(x - a) < 4 sigma_perp$, where the cells do not resolve the density of the bunch.
For $E_x$ and $E_z$ both sets leave out the samples that are closer than #interface-strip mm to an interface of the dielectric, because the normal component of $vb(E)$ jumps there and Meep interpolates across the jump.
$B_y$ is continuous and is compared everywhere.
The analysis forms the two numbers also against Meep with $r = #meep-levels.first()$.

*Uncertainty of the reference.* Meep with $r = #meep-levels.last()$ is not exact either.
Let $u_F (cal(S))$ be $op("err")_F (cal(S))$ with the values of Meep for $r = #meep-levels.first()$ in place of the values of the solver.
If Meep converges at second order, its error for $r = #meep-levels.first()$ is four times its error for $r = #meep-levels.last()$, so the error of the reference is about $u_F\/3$ (deduction). This includes the error of the interpolation, which is of second order in the cell width of Meep.

=== E28.meas02: Angle of the Cherenkov front
The measurement uses $E_z$, which the wave through the entry interface does not have.
For each cell layer $i$ with a center $-#fit-depths.at(1) <= x_i <= -#fit-depths.at(0)$ mm let $k_i$ be the index $k$ of the largest $abs(E_(z,(i,j_0,k)+bold(delta)_z^E)^(M-1\/2))$ among the samples of E28.meas01 with $z > z_"M"$,
and $z_i^*$ the place of the vertex of the parabola through $abs(E_z)$ at $k_i - 1$, $k_i$ and $k_i + 1$.
The least-squares line $z^* = z_"s" + x tan theta$ through the points $(x_i, z_i^*)$ gives the angle $theta$.
The analysis reports $theta$, $z_"s" - z_T$ and the rms distance of the points from the line, the same numbers $theta^"Meep"$ for the values of Meep at the same places, and $theta$ at earlier times from the frames of @E28-output.

*Purpose:* $theta$ against $theta_"c"$ shows that the wave beside the track is Cherenkov radiation. $theta - theta^"Meep"$ is the error of the solver, and $theta^"Meep" - theta_"c"$ is the effect of the edge on a front of this length.

=== E28.meas03: Continuity, gauge condition and Gauss's law
The residuals $C$, $G$ and $Gamma$ and their numbers $r_max$ and $r_2$ are those of E25.meas08 (@E25-medium-residuals, @E24-residual-metrics), in the cells that are at least two cells from every Mur face.
The program evaluates them at step 0, after every solve that is a multiple of $#residual-stride p$, and after the solve $M$.
They show what the window of the start costs, and that the dielectric starts without a residual.

*Expected behaviour.* These are predictions with their arguments, as in E25 (@E25-expected-section).
- *meas01.* $op("err")_F$ falls at second order with $p$ as long as it is large against $u_F\/3$. An $op("err")_F$ of this size no longer shows which program is closer to the continuum, and it need not fall further. Close to the edge the order is lower in both programs: Meep states an error between the first and the second order at sharp corners @oskooi2010meep[Section 3].
- *meas02.* $theta$ is below $theta_"c"$ and approaches it as the bunch moves on, because the front is short and bends into the edge wave. $theta - theta^"Meep"$ falls at second order.
- *meas03.* $C$ has the size of the rounding error. $G$ is exactly zero in the dielectric at step 0. $Gamma$ is too, except in the cell layer beside the entry interface: there it takes $E_z$ on the entry interface, which comes from $phi$ of the vacuum cell in front of it, where $W > 0$. Where $W$ falls, $Gamma$ is above the rounding error from step 0 (@E28-start), and $G$ follows from it by @E25-gauge-recurrence. Both stay bounded.

== Experiment E28 saved output and analysis <E28-output>
All field values are in the normalized units of the solver. `run.json` is the shared run record with $M$, $h_t\/h_"max"$, the largest error estimate of the integrals of the start and the scales of `UnitSystem`.

#table(
  columns: (auto, 1fr),
  inset: 4pt,
  align: left + top,
  stroke: 0.5pt,
  [`snapshot.csv`], [E28.meas01 and E28.meas02. One row per sample with the columns `component` (`Ex`, `Ez`, `By`), `x_mm`, `y_mm`, `z_mm` and `value`.],
  [`frames.bin`, \ `frames.csv`],
  [$E_z$ and $B_y$ of the samples of E28.meas01 after every solve that is a multiple of $#frame-stride p$, as 32-bit floating-point numbers `[frame][component][i][k]`, and one row per frame with `frame`, `step` and `time`. They give $theta$ at earlier times and a video.],
  [`residuals.csv`], [E28.meas03, with the columns of `residuals.csv` of E25.],
  [`planes.bin`, \ `planes.json`],
  [For figures and later analysis, not for a measurement: all six components of $vb(E)^(M-1\/2)$ and $vb(B)^(M-1\/2)$, each at its own place, as 32-bit floating-point numbers, for whole cell layers of the box.
    These are the layers $j$ with the lower faces $y = #plane-y.map(str).join(", ")$ mm, the layers $i$ with the lower faces $x = #plane-x.map(str).join(", ")$ mm and the layers $k$ with the lower faces $z = #plane-z.map(str).join(", ")$ mm (#rounded(plane-megabytes(levels.last()), digits: 0) MB on $p = #levels.last()$). `planes.json` lists the arrays with their shapes and places.],
  [`field_T/field_T-<M>.pvti`, \ `field_T/field_T.pvti.series`], [On $p = #whole-box-levels.map(str).join(" and ")$: $vb(E)^(M-1\/2)$ and $vb(B)^(M-1\/2)$ of the whole box, written by `FieldOutput` (#whole-box-levels.map(p => rounded(whole-box-gigabytes(p), digits: 1)).join(" and ") GB).],
  [`meep_r<r>_<input>.csv`], [Written by the Meep script: the rows of `snapshot.csv` of the run `<input>` with the values of Meep at the level $r$.],
  [`meep_r<r>_planes.h5`, \ #raw("meep_r" + str(meep-levels.first()) + "_field.h5")], [Written by the Meep script at $T$: the six field components on the same planes with their places on the grid of Meep, and for $r = #meep-levels.first()$ in the whole box.],
)

The observed order is that of E25 (@E25-analysis). The report shows
$E_z$ and $B_y$ of the compared window on $p = #levels.last()$ beside those of Meep and beside their difference, with the three fronts of @E28-waves,
a table of the errors of E28.meas01 with the observed orders and the uncertainty of the reference,
$theta$ against the position of the bunch with $theta^"Meep"$ and $theta_"c"$,
and the largest $r_max$ of $G$ and $Gamma$ with the changes in E28-L.

== What E28 does not test <E28-not-tested>
E28 does not test the spectrum, the energies, the polarization and the dependence on the gap, which belong to E25,
nor the Mur faces, a bunch that leaves the box or crosses a dielectric interface, or a dielectric of finite thickness.
`chdr_1d.py` is no reference for the field of E28, which is not in a steady state,
and an error that Meep and the solver share as finite-difference programs does not show.
