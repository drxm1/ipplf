#import "../../../docs/manual/preamble.typ": *

#let Real = math.op("Re")

#proposal[
  == Spectral flux through a surface <sec-spectral-flux>

  `spectralFlux` in `SpectralFlux.h` computes the energy per frequency that crosses a rectangle of cell faces.
  Its input is the record of one Fourier probe (@sec-fourier-probe), and it runs on rank zero after the gate.
  All variables in this subchapter are normalized solver variables.

  === What is summed

  We use the spatial indices of @sec-spatial-placement and the time levels of @sec-time-placement.
  The surface has the normal axis $d$ and the tangential axes $a$ and $b$ with $vb(e)_a times vb(e)_b = vb(e)_d$, so $(d, a, b)$ is $(x, y, z)$, $(y, z, x)$ or $(z, x, y)$.
  The orientation $s = plus.minus 1$ selects the direction $s vb(e)_d$ in which the flux counts as positive.
  The cells of the surface are
  $
    cal(S) = { bold(i) : i_d = i_S, thick (i_a, i_b) in R },
  $ <eq-flux-cells>
  with the layer $i_S$ along $d$ and an inclusive rectangle $R$ of tangential index pairs.
  In the staggered placement the surface $S$ consists of the positive $d$-faces of these cells.
  Their centers are $bold(i) + 1/2 bold(e)_d$ with $bold(i) in cal(S)$.
  For one cell of $cal(S)$ the flux reads the amplitudes of the six samples in the following table.
  "Before" and "after" refer to the direction $+vb(e)_d$.

  #table(
    columns: 3,
    inset: 5pt,
    stroke: 0.4pt,
    table.header([*Sample*], [*Along $d$*], [*In the plane of $S$*]),
    [$E_(a, bold(i) + 1/2 bold(e)_a)$],
    [half a cell before $S$],
    table.cell(rowspan: 3)[center of the cell edge parallel to $b$, \ $bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_a$],
    [$E_(a, bold(i) + bold(e)_d + 1/2 bold(e)_a)$],
    [half a cell after $S$],
    [$B_(b, bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_a)$],
    [on $S$],
    [$E_(b, bold(i) + 1/2 bold(e)_b)$],
    [half a cell before $S$],
    table.cell(rowspan: 3)[center of the cell edge parallel to $a$, \ $bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_b$],
    [$E_(b, bold(i) + bold(e)_d + 1/2 bold(e)_b)$],
    [half a cell after $S$],
    [$B_(a, bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_b)$],
    [on $S$],
  )

  The mean of a component along the normal is written with the location of its center,
  $
    ⟨F_c⟩_(bold(r)) = 1/2 lr((F_(c, bold(r) - 1/2 bold(e)_d) + F_(c, bold(r) + 1/2 bold(e)_d))).
  $ <eq-flux-mean>
  The spectral flux is the sum of two terms, $Phi_S (nu) = Phi_S^((1)) (nu) + Phi_S^((2)) (nu)$, with
  $
    Phi_S^((1)) = 2 s h_a h_b sum_(bold(i) in cal(S)) Real lr([
      ⟨hat(E)_a⟩_(bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_a) thin hat(B)_(b, bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_a)^*
    ]),
  $ <eq-flux-term-one>
  $
    Phi_S^((2)) = -2 s h_a h_b sum_(bold(i) in cal(S)) Real lr([
      ⟨hat(E)_b⟩_(bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_b) thin hat(B)_(a, bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_b)^*
    ]).
  $ <eq-flux-term-two>
  The hat denotes the transform of @eq-probe-transform, and all amplitudes are taken at the same frequency $nu$.
  The first term is sampled at the centers of the cell edges parallel to $b$ in the plane of $S$, the second at the centers of the cell edges parallel to $a$.
  The only interpolation is the mean of the electric amplitudes of the two layers that enclose the magnetic sample.
  The mean is linear, so the function forms it from the amplitudes and not from the time samples.

  Both factors of a product belong to one time.
  In R2 the samples are $E^(n-1/2)$ and the magnetic field $B^(n-1/2)$ that is averaged over both slots.
  `spectralFlux` reads the time level and the location of each channel from the record.
  It refuses a record in which the time levels of $vb(E)$ and $vb(B)$ differ, which is the case in R1.
  It also refuses the collocated placement.
  There the centered difference $D_c$ couples a cell layer only with its two neighbours, and Ampère's law with the centered curl does not hold, because the Laplacian of the update differs from $D_c dot D_c$.
  No product of $vb(E)$ and $vb(B)$ samples near the plane is then the energy flux of the update (deduction).

  `fluxProbeBox` returns the box that the probe of a surface needs, and `fluxProbeChannels` returns the four tangential channels.
  The limits of the probe apply to this box (@sec-fourier-probe).
  In the staggered placement $i_S$ therefore cannot be the last layer of an axis.
  On an axis that is not periodic, the layers of the box and the rectangle $R$ must exclude the outermost cell layer.

  === Why the fields are paired in this way

  The pairing of @eq-flux-term-one and @eq-flux-term-two is the energy flux of the leapfrog update itself (deduction).
  Consider the slab of the cell layers $i_1 < i_d <= i_2$ over a cross-section that is periodic along $a$ and $b$.
  Each sample gets the weight $w$, the part of its control volume that lies in the slab.
  The weight is one inside the slab, one half on the two bounding planes and zero outside.
  Define
  $
    W^n = (Delta V) / 2 sum_bold(i) sum_c lr([ w thin epsilon thin E^(n+1/2) E^(n-1/2) ])_(c, bold(i) + 1/2 bold(e)_c)
    + (Delta V) / 2 sum_bold(i) sum_c lr([ w thin (B^("raw", n))^2 ])_(c, bold(i) + bold(delta)_c^B),
  $ <eq-flux-slab-energy>
  with the harmonic face permittivity of @eq-O1VS-epsd and $Delta V = h_x h_y h_z$.
  A bracket with a subscript takes all its factors at that component and location.
  The energy of the slab changes by
  $
    W^n - W^(n-1) = -h_t lr([ P^(n-1/2) (i_2) - P^(n-1/2) (i_1) ]),
  $ <eq-flux-balance>
  $
    P^(n-1/2) (i_S) = h_a h_b sum_(bold(i) : i_d = i_S) lr([
      ⟨E_a⟩_(bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_a)^(n-1/2) thin B_(b, bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_a)^(n-1/2)
      - ⟨E_b⟩_(bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_b)^(n-1/2) thin B_(a, bold(i) + 1/2 bold(e)_d + 1/2 bold(e)_b)^(n-1/2)
    ]).
  $ <eq-flux-plane-sum>
  So $P^(n-1/2) (i_S)$ is the energy per time that crosses the plane of the layer $i_S$ along $+vb(e)_d$.
  The two terms of the spectral flux are its form in the frequency domain.

  The argument uses two discrete laws.
  The reconstructed fields obey $(B^("raw", n) - B^("raw", n-1)) \/ h_t = -C_+ E^(n-1/2)$ by construction, with the forward curl $C_+$ from the cell faces to the cell edges.
  Where the charge, the current and the gauge residual are zero, the O1-VS update (@sec-O1VS-implementation) gives $epsilon (E^(n+1/2) - E^(n-1/2)) \/ h_t = C_- B^("raw", n)$ at each electric sample, with the backward curl $C_-$ (deduction).
  Insert both laws into $W^n - W^(n-1)$ and use $B^(n-1/2) = 1/2 (B^("raw", n) + B^("raw", n-1))$.
  The permittivity cancels before the sums are rearranged, so the result also holds where the surface lies on a dielectric interface.
  Each pair of an electric and a magnetic sample that the curl couples then appears once, with the difference of the two weights as its factor.
  Only the pairs on the two bounding planes remain.
  @schuhmann2001DiscreteEnergyFIT[Eq. (30)] gives the balance for continuous time on a closed grid.
  The text after that equation states that a part of the grid needs an energy-flow vector with locally interpolated components.
  The mean of @eq-flux-mean is such an interpolation (deduction).

  === What the value means

  $Phi_S$ is the discrete form of
  $
    (dif W_S) / (dif f) = 2 integral_S Real lr((hat(vb(E)) times hat(vb(H))^*)) dot vb(n) dif A,
    quad hat(vb(E)) (vb(x), f) = integral vb(E) (vb(x), t) thin e^(2 pi i f t) dif t,
  $ <eq-flux-continuum>
  with $vb(n) = s vb(e)_d$, $f = nu \/ h_t >= 0$ and $vb(H) = vb(B)$ (@constitutive-H).
  The integrand is that of @oskooi2010meep[Sec. 5.1, Eq. (5)], which has the conjugate on $vb(E)$ and the same real part.
  The factor two comes from the Parseval identity of a real signal, written for positive frequencies only (deduction).
  The products are formed from the transforms, because the transform of the instantaneous flux is not the flux of the transforms @oskooi2010meep[Sec. 5.1, footnote 3].
  `spectralFlux` applies no division by the number of samples, the window sum or the area.
  The unit of $Phi_S$ is the energy unit times the time unit.
  By @units-scale-relation-t and @units-scale-relation-energy the SI value is $U_0 (L_0 \/ c) Phi_S$ in joule per hertz, at the frequency $nu c \/ (h_t L_0)$.

  A value has one of two readings.
  If a rectangle gate contains the whole signal at the surface, the Parseval identity of @eq-probe-transform gives
  $
    integral_0^(1 \/ (2 h_t)) Phi_S dif f = s h_t sum_n P^(n-1/2) (i_S).
  $ <eq-flux-parseval>
  The right side is the energy that the update moved through $S$ (deduction).
  $Phi_S (nu)$ is then this energy per frequency, with the resolution $1 \/ (N h_t)$.

  If the signal is steady and repeats with the period $T_p$, the spectrum consists of the lines $f_m = m \/ T_p$.
  An example is a bunch in a box that is periodic along its direction of motion.
  At a line the density of a single period is
  $
    Phi_S^"single" (f_m) = Phi_S (nu_m) lr(((T_p) / (S_1 h_t)))^2, quad nu_m = m h_t \/ T_p,
  $ <eq-flux-periodic>
  with the window sum $S_1$ of the record (deduction).
  The probe sum of such a signal is $S_1 h_t$ times its Fourier coefficient, and that coefficient is the transform of a single period divided by $T_p$.
  The relation is exact for a rectangle gate over whole periods.
  Otherwise the lines leak into each other, and the Hann window reduces this leakage @heinzel2002SpectrumSpectralDensity[Sec. 8].

  === Output and the difference of two runs

  For each frequency `spectralFlux` returns $Phi_S^((1))$ and $Phi_S^((2))$ and, for each term, the sum of the magnitudes of its summands.
  This sum is the scale of the cancellation within the term, which is large in the near field of a bunch.
  It is not a flux.
  The two terms are the two Cartesian parts of the flux, and in general they are not its TE and TM parts.
  All sums are compensated @ogita2005AccurateSumDot[Algorithms 3.1 and 4.1].
  On request the function also returns both summands for every cell of $cal(S)$.

  `subtract` replaces the amplitudes of one record by the difference of two records with the same gate, time step, window, box, channels and frequencies.
  For a run with a structure and a second run without it, the difference is the transform of the field that the structure adds, and `spectralFlux` of the difference is the flux of that field @oskooi2013sources[Sec. 4.3].
  The flux is quadratic in the fields, so the difference of the two fluxes is another quantity.

  === What the tests establish

  Two closed forms test the function in `test_spectral_flux.cpp`.
  In the first the record holds $hat(F)_(c, bold(r)) = F_(0,c) thin e^(i vb(k) dot vb(x)_bold(r))$ at every sample location, with free complex amplitudes $F_(0,c)$.
  With the area $A$ of $R$ the two terms are
  $
    Phi_S^((1)) = 2 s A cos((k_d h_d) / 2) Real lr((E_(0,a) B_(0,b)^*)), quad
    Phi_S^((2)) = -2 s A cos((k_d h_d) / 2) Real lr((E_(0,b) B_(0,a)^*)).
  $ <eq-flux-test-host>
  The cosine comes from the mean over the two layers.
  The electric amplitude of one layer alone gives $Real(E_(0,a) B_(0,b)^* e^(minus.plus i k_d h_d \/ 2))$, so this test detects a missing mean.

  In the second the solver evolves the plane wave $vb(A) = vb(A)_0 cos(vb(k) dot vb(x) - omega t)$ with $phi = 0$ in a periodic box with a homogeneous permittivity $epsilon_r$.
  Let $K_c = (2 \/ h_c) sin(k_c h_c \/ 2)$ with $vb(K) dot vb(A)_0 = 0$, and $Omega = (2 \/ h_t) sin(omega h_t \/ 2)$.
  The sampled wave solves the update exactly if $epsilon_r Omega^2 = abs(vb(K))^2$, and the time step $h_t = (2 sqrt(epsilon_r) \/ abs(vb(K))) sin(pi \/ N_p)$ makes one period equal to $N_p$ steps (deduction).
  For a rectangle gate over whole periods with $T = N h_t$, at $nu = 1 \/ N_p$ and with the area $A$ of the full cross-section,
  $
    Phi_S^((1)) = s / 2 T^2 A thin Omega cos((k_d h_d) / 2) cos((omega h_t) / 2) A_(0,a) (vb(K) times vb(A)_0)_b,
  $ <eq-flux-test-solver-one>
  $
    Phi_S^((2)) = -s / 2 T^2 A thin Omega cos((k_d h_d) / 2) cos((omega h_t) / 2) A_(0,b) (vb(K) times vb(A)_0)_a.
  $ <eq-flux-test-solver-two>
  The solver gives both values to rounding on one rank and on two ranks, also where the two layers of the surface lie on different ranks.
  This test covers the path from the update through the probe and the gather to the flux, and the common time of $vb(E)$ and $vb(B)$.
  It cannot detect a missing mean, which only the first test covers.
  Neither test measures the error of the flux against the continuum.
]
