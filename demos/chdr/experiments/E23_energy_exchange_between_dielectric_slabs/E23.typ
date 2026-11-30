#import "../E22_guided_modes_of_dielectric_slab/guidedModeValues.typ": epsilon-slab, slab-thickness, box-length
#import "../../docs/manual/preamble.typ": manual-layout, manual-references

#show: body => if sys.inputs.at("standalone", default: "false") == "true" {
  manual-layout(title: "E23. Energy exchange between two dielectric slabs")[
    #set text(size: 10pt)
    #set par(leading: 0.54em)
    #body
    #manual-references()
  ]
} else { body }

= E23. Energy exchange between two dielectric slabs <experiment-e23>

How accurately does the solver carry energy from one slab to the other through a vacuum gap?
In E22 one guided mode had a fixed transverse profile.
Two identical slabs support a mode that is even about the center of the gap and another that is odd.
Their sum can concentrate energy on one side. Their frequencies differ,
so their relative phase changes and the energy moves to the other side and back.
E23 measures the time for this exchange and how much energy arrives.
It also compares the numerical and analytic energy fractions throughout two exchange cycles.

== Geometry and initial field

Use the periodic box, axes, material, potentials, component positions and R2 field time of E22.
In units of $L_x$ the box has length $L = #int(box-length)$ along $z$.
Each slab has thickness $d = #int(slab-thickness)$ and relative permittivity $epsilon_s = #epsilon-slab$.
The central vacuum gap has width $g$. With the origin at its center,
the slabs fill $a < abs(z) < b$, where $a = g/2$ and $b = a + d$.
The outer vacuum gap, across the periodic boundary, has width $W = L - 2 b$.
All four dielectric interfaces lie on cell faces.

#table(
  columns: (auto, 1fr, auto),
  inset: 5pt, stroke: 0.4pt,
  table.header([Pair], [Central gap $g/L_x$], [Cells across gap at $N_x=24$]),
  [Lowest even and odd modes], [$1/12, 1/4, 1/2$], [2, 6, 12],
  [Third even and third odd guided modes], [$2$], [48],
)

Run both polarizations for every row on the first three E22 meshes,
$N_x = 24, 48, 96$. Use $N_y = 2$, $N_z = 16 N_x$, cubic cells, and E22's time step
$Delta t = 0.99 h/sqrt(3)$ with O1VS, the Standard stencil and R2.
The lowest pair gives a width scan at fixed mode order.
For each of the three narrower gaps the continuum condition below has only two odd guided roots
for either polarization. At $g=2 L_x$ the third odd root exists in both.
This fourth case measures exchange close to cutoff, where appreciable field can also reach the outer gap.

== Reference for the periodic box

Use the wavenumbers $k_x$, $q$, $kappa$ and the fields in E22, “Profile and mode condition” and “Potentials and fields”,
and its mean of the two limiting normal TM components on each dielectric interface.
The following condition is obtained by matching those fields at the four interfaces
using the tangential and normal conditions of @chew2014generalizedgauge[§3, Eqs. (23)–(26)].
For $z >= 0$, set $H= tanh$ for even parity or $H= coth$ for odd parity,
and $G=cosh$ or $G=sinh$, respectively.
Set $sigma=1$ for TE and $sigma=1/epsilon_s$ for TM.
Let $v_i = kappa H(kappa a)$ and $v_o = kappa H(kappa W/2)$. With $f(a)=1$ before normalization,
$
 f(z) = cases(
 G(kappa z)/G(kappa a) & quad 0 <= z < a,
 cos(q(z-a)) + v_i/(sigma q) sin(q(z-a)) & quad a <= z <= b,
 f(b) G(kappa (L/2-z))/G(kappa W/2) & quad b < z <= L/2.
 )
$
Extend $f$ to negative $z$ by its parity. Both $f$ and its weighted derivative are continuous
at $a$ by construction. At $b$ the condition $sigma f'(b^-) = -v_o f(b)$ gives
$
 (v_i+v_o) cos(q d) + ((v_i v_o)/(sigma q) - sigma q) sin(q d) = 0.
$ <E23-roots>
Select the first or third root of each parity in order of increasing frequency
in the guided band $k_x/sqrt(epsilon_s) < omega < k_x$.
The boundary condition at $L/2$ accounts for the periodic images even close to cutoff.

Scale each mode to the same continuum energy integrated over a complete box,
using E22's electric and magnetic energy density and the exact fields.
Choose the relative sign that maximizes the energy in $z>0$ at $t=0$.
Load the sum of the two potentials at both E22 history times, with the respective mode frequencies.
The continuum solution at later times is their sum with phases $k_x x - omega_p t$,
where $p$ is even or odd. Its exchange period is
$T = (2 pi)/(omega_"odd" - omega_"even")$.
The individual mode energies are constant. The cross term in the energy on one side oscillates
with period $T$, by the product of the two fields integrated over the full $x$ period.
The profiles of the two modes differ, so the maximum energy fraction must be computed for each pair.

== Measurements

At step $n = j N_x/8$ observe the reconstructed fields at $t_j=(n-1/2)Delta t$.
Include $j=0$ and end at the first such step with $t_j >= 2 T$.
For all comparisons, the solver evaluates the reference on the same component positions and at the same time.

*E23.meas01. Exchange period.* Let $F$ be $E_y$ for TE and $B_y$ for TM.
For each parity $p$ use the E22.meas01 complex projection on its scalar field,
$
 c_(p,j) = (2 sum_bold(i) F^"num"_bold(i)(t_j) overline(cal(F)_(p,bold(i))(t_j))) /
 (sum_bold(i) abs(cal(F)_(p,bold(i))(t_j))^2).
$
Here $cal(F)_(p,bold(i)) = f_p(z_bold(i)) exp(i(k_x x_bold(i) - omega_p t_j))$
includes the chosen sign and scale. Opposite parities are orthogonal on the sampled periodic lattice.
Unwrap the phase of each coefficient in observation order and use the E22.meas01 least-squares slope
$s_p$ to find $omega_p^"num" = omega_p - s_p$.
Report both frequency errors, the signed relative error of the splitting
$(Delta omega^"num")/(omega_"odd"-omega_"even") - 1$,
and $T^"num"=(2 pi)/(Delta omega^"num")$ for a positive measured splitting,
where $Delta omega^"num" = omega_"odd"^"num" - omega_"even"^"num"$.
A reversed or unresolved splitting remains in the table.
As a check on the fit, repeat it for $t_j < T$ and $t_j >= T$.
Flag a splitting as unresolved if either coefficient vanishes, either fit has fewer than two
phase samples, or the two estimates differ by more than 5% of the continuum splitting.
Record the two estimates even if this check fails.

*E23.meas02. Transferred energy.* Apply E22's energy sum to the numerical fields and, separately,
to the sum of the two exact fields. Denote either sum over the whole box by $U_j$.
In $U_(R,j)$ multiply each electric or magnetic summand by a weight at its own sample height.
Use one for $0<z<L/2$, zero for $-L/2<z<0$, and one half on the two dividing planes.
The sampled fraction in the receiving half is $P_j=1-U_(R,j)/U_j$.
Report the smallest and largest measured and reference $P_j$,
and the maximum of $abs(P_j^"num" - P_j^"ref")$ at matched times.
To separate a late arrival from too little or too much energy arriving,
also give $max_j P_j^"num" - max_j P_j^"ref"$ with its sign.
Report the energy fraction in the receiving *dielectric slab* at the sampled maximum of $P^"ref"$
in the first cycle ($t_j<T$, earliest in case of a tie). Retain the same quantities at the
full-run maximum and the independent numerical and reference maxima of the slab fraction.
Use the same weights with the
plane pair $-b,-a$ bounding that slab. This distinguishes energy in the material from energy in the vacuum.
Neither regional sum measures the flux through the central gap alone.

*E23.meas03. Energy of the whole field.* From E23.meas02 save the largest
$abs(U_j^"num"/U_0^"num"-1)$ over the run. This is E22's reconstructed field energy.
An error in the exchange period can accumulate even when this energy stays nearly constant.

== Output and interpretation

Each input fixes the polarization, gap, mode order and mesh.
`run.json` records the input, revision, material and mesh, both continuum roots with their parity,
frequencies and vacuum decay constants, normalization, time step, cadence, last step and run completion.
`observations.csv` records the step, R2 time, real and imaginary parts of both coefficients
and the whole-box, positive-half and receiving-slab energies of the numerical and reference fields.
The analysis uses only these solver records.

Show every case and every mesh, with signed splitting error and energy-fraction error in percentage points.
Give the finest-pair convergence order $log_2(abs(e_(48)/e_(96)))$ where defined,
and mark sign changes, zero errors and unresolved fits.
The accuracy targets for the finest grid are 1% in frequency splitting and one percentage point
in the time-dependent transfer fraction. Report any non-decreasing error and the largest whole-box energy drift.
Compare the signed peak-amount error separately with one percentage point.
The two-cell gap and the near-cutoff pair stay in the comparison if either misses a target.
These results concern freely evolving coupled modes. A three-layer transmission coefficient for
an incident wave or a decay length at the prescribed frequency of a moving charge needs a separate measurement.

== Additional output for movies <E23-movie>

*E23.movie01. Native field planes.* Supplementary runs on $N_x=96$ can enable
`observations.movie_plane.enabled`.
Save the instantaneous native scalar field $E_y$ for TE or $B_y$ for TM,
at global storage index $j=0$, all $i=0,dots,95$ and every second normal layer
$k=2r$, $r=0,dots,767$.
The positions and times are those of the reconstructed field in E22.

The exchange timeline has targets $m T/120$ for $m=0,dots,240$.
The opening timeline has targets $m T_c/24$ for $m=0,dots,48$,
with $T_c=2 pi/macron(omega)$ and $macron(omega)=(omega_"even"+omega_"odd")/2$.
For each positive target select the completed step with the nearest R2 field time,
choosing the later step in a tie.
Both timelines start at step zero.
The last exchange frame uses the prescribed final experiment step.
Save overlapping steps once, retaining their indices in both timelines.

`movie_plane.f32` stores the sampled scalar field as little-endian float32,
with array order frame, normal layer, tangential cell.
`movie_frames.csv` saves the frame index, completed step, field time and both timeline indices.
It also saves the minimum, maximum and sum of squares of the selected
double-precision samples before conversion.
`run.json` records the array shape, native offsets, sample positions and spacing,
rank intervals, and both periods under `effective.movie_plane`.
The saved z coordinates are relative to the gap center.
The standard E23 observations retain their prescribed schedule.

*Analysis clarification, 30 November 2026, before the runs.*
The maximum at matched times includes phase drift over both cycles.
The two independent maxima measure the amount transferred even when the arrival is late.
Sampling can put the larger of two successive reference peaks in either cycle.
The first-cycle slab value compares the same transfer on every mesh.
