# TC6: three small nodes

Written and committed before the tests first ran against virgil. One test file per node, so that each check goes through no
reference code but the node it checks. All inputs are deterministic: no test here builds a random generator.

## `crosscheck.identities`

`tests/test_identities_closed_forms.py`. Our own harness: the identities of the Fourier transform and a direct quadrature.

**Expected values** (mathematics; sign and axes from OIFITS), at offset d in mas East and North, with q in cycles per radian:

- point: V = exp(−2πi q·d);
- uniform disk of diameter θ: V = 2J₁(x)/x · exp(−2πi q·d), x = πθ|q|;
- circular Gaussian of FWHM φ: V = exp(−(πφ|q|)² / (4 ln 2)) · exp(−2πi q·d).

The quadrature (Gauss-Legendre in radius, the trapezoid rule in azimuth; one cell for the point) must match each, and each
identity (zero spacing, Hermitian symmetry, shift, similarity, rotation) must hold for the closed forms. All three have a
non-zero offset for the rotation and similarity checks, so a rotation changes them. A rotation by θ North through East takes a
point at position angle ψ to ψ + θ. The helpers the identities stand on (`rotate_offsets`, `unit_vector`, `gauss_legendre`
away from [0, 1], `periodic_nodes`) are checked against their definitions.

**Tolerances.** Identities on closed forms: 1e-12 (float64 roundoff on phases of tens of radians). Quadrature against closed
form, and its own convergence bound: 1e-10 (the rules are spectrally convergent; a Gaussian cut at 8σ loses 1e-14 of its flux).

**Wrong versions**, each as a broken copy put into the harness and as a wrong model given to the correct harness (residual
above 0.01): the sign of the shift phase; a scale applied to the image but not the uv plane; a rotation in the wrong sense.
Also: a brightness that is not real and a flux that is not normalized must show in `hermitian` and `zero_spacing`, and a
rule too coarse for its integrand must show in the convergence bound. `tests/test_fourier_identities.py` already covers
swapped axes, degrees read as radians and mirrored brightness; they are not repeated.

## `virgil.imaging.unscalable_nuisances`

`tests/test_unscalable_nuisances.py`.

**Expected value** (mathematics). If the covariance of the data is s² times itself when every error is multiplied by s, then
χ²(s) = χ²(1)/s². So the list is empty exactly when that holds. χ² is the sum of squares of
`virgil.likelihood.whitened_residuals`; "multiplying every error" is done by writing a second OIFITS file with every error
column multiplied by s = 0.5 and 3, and applying the same settings to it.

**Empty, and scaling holds** (relative tolerance 1e-9, roundoff of the whitening): plain data with four and with three
telescopes; visibility amplitudes; triple amplitudes; projected differential phases; all three extra blocks together; and
differential phases whose prior width and modes have been removed again.

**Not empty, and scaling fails** (χ²(s) s² differs from χ²(1) by more than 1 %, at both s): calibration gains (widths, and
modes alone); closure offsets (triangle, baseline, modes alone); normalized flux (virgil's default scale prior), flux and
correlated flux; differential phases with a prior width, with modes, with both; a plain block before a block with a nuisance.
The nuisance widths are several times the errors and the data carry residuals of the nuisance's shape, so the difference is
large. The wording of the phrases is not asserted.

**Wrong versions** (not named in the brief): a list that leaves out gains, offsets, marginalized blocks, finite prior widths or
modes; the same checks must reject each. Each is made by hiding that part of the data from the real function.

## `virgil.epochs.default_memory_budget`

`tests/test_default_memory_budget.py`.

**Expected values.** On the CPU, 2³⁰ bytes: virgil's `docs/pipeline.md` at v0.4.2 says "1 GiB on a CPU". The value on an
accelerator cannot be checked on CI and is not.

A budget only sets batch sizes, so a position grid gives the same numbers with the default, with 2³⁰ given explicitly, and with
2³⁰ // 50. The budget is only read for data with gains or closure offsets, so the data are two nights, one with each. Both ways
through `epoch_positions` and `broad_loglike` (each with the coarse pass, and `coarse_nats=None`) are run.
Changed after the first run: the wrong version that depends on the batch size did not show in `epoch_positions`, which reports
peaks refined outside the batches, so that control runs on `broad_loglike`, whose numbers are the grid itself (and its
every-point path was added). Relative tolerance 1e-9 (the
same operations in different batches). Premises asserted in the test: leaving the budget out reads `default_memory_budget`, and
the small budget gives smaller batches.

**Wrong versions** (not named in the brief): a default of 2³³ or 10⁹ on the CPU; a grid whose numbers depend on the batch size.

## Change after the first run: the data of `unscalable_nuisances`

The first run had every empty-list case passing and 11 of the 12 nuisance cases below the 1 % threshold: scaling did fail, but
by less (two of the cases shown in the output: 0.07 % and 0.06 % at s = 0.5). The design was wrong, not the expectation. With a
Gaussian prior on a nuisance, χ²(s) is close to R/s² + c, with c the prior term (residual / prior width)² of what the nuisance
absorbs, so the departure is c (s² − 1) / (R + c). The first data gave a large R (a model of 1.2 mas against data of 1.0 mas,
and every nuisance's residual in every case) and a small c (residuals no larger than the prior widths). Now the data are the
model's own disk plus a sin pattern of one error, each nuisance case adds only the residual of its own shape, and that
residual is several prior widths. The threshold, the scales and the wrong versions are unchanged.

## Change after review: roots and one wrong model

The memory budget checks compare virgil with its own documentation and with itself. Nothing outside virgil enters, so their
root is `self-consistency`, not `mathematics`, and they cannot make the node verified on their own. The wrong model for the
similarity check was the right model given a wrong `s`; it is now an image scaled by 1/S, held against the true S. Expected
values and tolerances are unchanged.

So TC6 verifies two nodes (`crosscheck.identities` and `virgil.imaging.unscalable_nuisances`). The third,
`virgil.epochs.default_memory_budget`, is checked only against virgil itself: how many bytes a batch may take by default is a
choice virgil makes about its own memory use, so no publication, standard or other code says what it should be.

The same change adds one wrong version of `crosscheck.identities`: a zero spacing with unit modulus and the wrong phase.

## Change after review: checks that could not see some faults

Added before they first ran. Expected values come from the same mathematics; no tolerance changes.

- `crosscheck.identities`. One offset and circular sources cannot tell a rotation from the reflection that sends that offset to
  the same place, so the rotation identity is also held at a second offset, (2.0, 5.5) mas, and that reflection is a wrong
  version. `rotate_offsets` is checked on the East and North unit vectors, and the four-point Gauss-Legendre rule on every power
  from 0 to 7.
- `virgil.epochs.default_memory_budget`. 2^30 // 50 did not split the coarse pass of 243 points into batches. The small budget
  is now 10^6 bytes, every batch must be below 243, the default must take the same batches as 2^30 given explicitly, and a
  coarse pass that depends on its batch size is a wrong version.
- `virgil.imaging.unscalable_nuisances`. One dataset has gains, closure offsets, normalized flux and a differential-phase
  prior together: four distinct entries. A list cut to its first entry is a wrong version. The sentence above, "the list is
  empty exactly when that holds", said more than is tested: the checks are that an empty list means the errors rescale, and that
  each listed nuisance, with data, gives a non-empty list and no rescaling.

## Change after the next run: the coarse pass needs a narrow cut to show

The coarse-pass wrong version was not rejected. `broad_loglike` returns a log-mean over the grid, and the points that keep
their coarse score lie about 30 nats (the default `coarse_nats`) below the best, so their values cannot reach the output. A
fifth path, `coarse_nats=2` with `coarse_margin=0`, keeps coarse scores that do count; it is checked at the same tolerance,
and the coarse-pass wrong version runs on it.
