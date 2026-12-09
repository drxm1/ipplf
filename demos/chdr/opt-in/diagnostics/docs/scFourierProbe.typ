#import "../../../docs/manual/preamble.typ": *

#proposal[
  == Running time transform of the Fourier probe <sec-fourier-probe>

  `FourierProbe` in `FourierProbe.h` accumulates the transform in time of selected field components at the cells of a box, for a list of frequencies.
  It stores no time history.
  `spectralFlux` forms a flux from these transforms (@sec-spectral-flux).
  All variables in this subchapter are normalized solver variables.

  === What is accumulated

  A channel is a quantity and one of its Cartesian components, for example $E_y$.
  The quantities are the electric field $vb(E)$, the magnetic field $vb(B)$ of the output, the raw magnetic field, the scalar potential $phi$, the vector potential $vb(A)$ and the current density $vb(J)$.
  After $n$ completed solves the probe reads one sample of each channel at each cell $bold(i)$ of its box.
  `LevelContract` gives the location of this sample (@sec-spatial-placement) and its time level (@sec-time-placement).
  We write the time level as $n + m_F\/2$ with an integer $m_F$ that belongs to the channel.
  The sample is then $F_(c, bold(r))^(n + m_F\/2)$, at the location $bold(r)$ and at the time $t_(n + m_F\/2)$.
  In R2 the electric field and the magnetic field that is averaged over both slots have $m_F = -1$, and the raw magnetic field has $m_F = 0$.

  The probe reads the current density from the source field.
  After $n$ completed solves the program writes $vb(J)^n$ as the source for the next solve (@sec-time-placement), but only after the observation.
  At the observation the source field therefore still holds $vb(J)^(n-1)$, the source of the last solve, and the current density has $m_F = -2$.
  `LevelContract::sourceIndexAtObservation` gives this index $n - 1$.
  The probe does not average $vb(J)^n$ and $vb(J)^(n-1)$.
  After $n = 0$ completed solves no source is written yet, so a gate with a channel of $vb(J)$ must start at $n_0 >= 1$.

  The gate is the range $n_0 <= n < n_0 + N$ of completed solves.
  For a frequency $nu$ in cycles per step with $0 < nu < 1\/2$ the probe accumulates
  $
    hat(F)_(c, bold(r)) (nu) = h_t sum_(n = n_0)^(n_0 + N - 1) w_(n - n_0) thin F_(c, bold(r))^(n + m_F\/2) thin e^(2 pi i nu (n + m_F\/2)).
  $ <eq-probe-transform>
  This is the sum of @oskooi2010meep[Sec. 5.1, Eq. (6)] with a window $w$ and with the time level of each channel in the phase.
  The time kernel is $e^(+i omega t)$ with $omega = 2 pi nu \/ h_t$.
  The factor $h_t$ is the weight of the rectangle rule, and the sum is not divided by the number of samples.
  The window is the rectangle, $w_j = 1$, or the Hann window $w_j = 1/2 (1 - cos(2 pi j \/ N))$ @heinzel2002SpectrumSpectralDensity[Eq. (17)].
  The record stores the window sums $S_1 = sum_j w_j$ and $S_2 = sum_j w_j^2$ @heinzel2002SpectrumSpectralDensity[Eqs. (19), (20)].

  The probe does not interpolate.
  Each amplitude belongs to the location of its own sample.
  In the staggered placement the amplitudes of two components with the same array index $bold(i)$ therefore belong to two different points.
  Each channel carries its own time level in the phase, so the amplitudes of channels with different time levels refer to one time origin.

  === What the record holds

  Each cell has one running sum for each channel and frequency, on the rank that owns the cell.
  After the gate, `gather` collects all sums on rank zero in a `ProbeRecord`.
  The record holds the amplitudes ordered by cell, channel and frequency, the global index of each cell, the location of each sample, the frequencies, the gate, the window sums and the `LevelContract`.
  Each rank sends only its owned cells, and rank zero copies them without arithmetic.
  The record therefore does not depend on the number of ranks.

  The probe has three limits.
  The box must lie inside the global index range, also on a periodic axis.
  On an axis that is not periodic, a box with a channel of $vb(E)$, $vb(B)$, the raw magnetic field or $vb(J)$ must not contain the outermost cell layer.
  The update of this layer reads no source.
  For $P$ cells, $C$ channels and $F$ frequencies the record holds $2 P C F$ numbers, and this count must not exceed $2^31 - 1$.
]
