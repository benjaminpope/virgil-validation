# TC8: `virgil.orbits.GaiaEpochAstrometry`

Written and committed before the test first ran against virgil. These checks were chosen after VR-1's first look, aimed at nodes
the trust graph showed as unverified.

## Node

`virgil.orbits.GaiaEpochAstrometry`: `model`, `errors`, `whitened_residuals`, `loglike`, `term` and `from_votable`, in
`tests/test_gaia_epoch_astrometry.py`. Argument names, units and refusals are taken from virgil's docstrings of the class, its
methods and `KeplerOrbit`, and from the "Orbits" section of its `docs/conventions.md`.

## Expected values

A reference written by a Sonnet subagent in an empty folder from the reference spec of the TC8 brief, NumPy and SciPy only. It has
not seen virgil (`scripts/blind_audit.py`: pass). The message that started it added to the spec only how accurate the functions had
to be (about 1e-10 of the semimajor axis, e up to 0.95, arrays of times over several periods), that they be documented, where to
work and how to run Python. The file is `tests/_gaia_reference.py`, unchanged. It solves Kepler's equation by bisection and checks
itself against a numerical integration of the two bodies.

## Signs and units, and where each comes from

The test owns the mapping between the public Gaia layout, the reference and virgil.

| statement | source |
|---|---|
| The scan angle θ is a position angle, North through East, and the along-scan coordinate is w = a sin θ + d cos θ, with a local East and d local North | Gaia DR4 documentation, section 4.5.1.2, Eq. (4.142) ("θ, the position angle of the scan") and Eq. (4.137) (p0 is East, q0 is North) [1]; `epoch_astrometry.scan_pos_angle` [2] |
| Parallax adds ϖ f_w to w, with f_w the published `parallax_factor_al`, "the derivative of the along-scan local plane coordinate w with respect to the parallax" | [1] Eq. (4.140) and (4.145); [2]. Lindegren et al. (2012) Eq. (4) has the source direction shifted by −ϖ b_G/A_u (b_G is Gaia's barycentric position); the published factor already carries that sign |
| Orbit: a = B X + G Y, d = A X + F Y, the A, B, F, G of the photocentre | [1] Eq. (4.140) |
| μα* = (dα/dt) cos δ and μδ = dδ/dt, in TCB | Lindegren et al. (2012), arXiv:1112.4139, sections 3.1 and 3.2 |
| Proper motion is per Julian year of 365.25 d | the TC8 brief and the reference spec. Neither section 3 of Lindegren et al. nor the two Gaia pages states the year; J2017.5 = JD 2457936.875 = J2000.0 + 17.5 × 365.25 d is on that scale |
| Position angle of the orbit's node and argument of periastron | virgil `docs/conventions.md`: Ω is "the PA of the **ascending node**, defined as the node where the secondary *recedes*"; ω is "the **secondary's** argument of periastron". The reference spec says the same, so no mapping |
| `dt_peri` | `KeplerOrbit`: "time of periastron minus ``t_ref`` (days)". The reference takes t = MJD − orbit.t_ref and T = dt_peri |
| `phot_scale` = B − b (mass fraction minus light fraction of the secondary) | `model`: "``f - β`` ... the photocentre moves as ``-phot_scale`` times the relative position". The reference derives (b − B) r from the two centres: the same |
| `dra0`, `ddec0` are the barycentre's offset at the data's `t_ref` | `model` and the `t_ref` parameter: "of the barycentre's position and proper motion; by default the first epoch" |
| `obs_time_tcb` is ns since J2010.0 (TCB) = MJD 55197.0; add `obs_time_bary_corr` (ns, barycentric minus at Gaia) | [2] |
| The ten CCD entries are SM, then AF1 to AF9 | [2] |
| DR4 reference epoch J2017.5 TCB = MJD 57936.375 | [1] (tangent point taken at J2017.5) |

[1] https://gea.esac.esa.int/archive/documentation/GDR4/Data_processing/chap_cu3ast/sec_cu3ast_epoch_data/ssec_cu3ast_epoch_astrom.html

[2] https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html

Lindegren et al. (2012) section 3 does not itself define the scan angle: that comes from [1] and [2].

## Checks

All inputs are fixed arrays (no random generator), so the seed sweep does not apply.

| check | compared | inputs |
|---|---|---|
| predicted position | `model` against reference relative orbit, photocentre, barycentre motion and projection | e = 0, 0.6, 0.95; i = 0, 90 and general; periods such that the data span 2.5 to 50 orbits; points at periastron; scan angles in all four quadrants; proper motion, parallax, offset |
| each term alone | the same, with only the offset, proper motion, parallax or orbit non-zero | |
| two reference times | the same, with the data's `t_ref` different from the orbit's, and the default (first epoch) | |
| photocentre | the same, with the secondary dark (b = 0), equal mass and light (B = b: the orbit must not show), and b > B (sign flips) | |
| likelihood | `whitened_residuals`, `loglike`, `term` and its `log_norm` against the reference's Gaussian log density and residuals over sqrt(σ² + s²) | s = 0 and 0.3 mas, unequal σ |
| VOTable | `from_votable` on a small file written by the test: column names, units and layout of [2] | SM column dropped; masked values dropped; AGIS flag, both settings; a multi-source table and a single-source file with PARAMs; `merge_transits=True` against inverse-variance weighted means (scan angle as a direction on the circle, including across ±180°) and error 1/sqrt(Σ 1/σ²) |
| refusals | the documented `ValueError`, `TypeError`, `NotImplementedError` and `UserWarning` cases | |

## Tolerances

- Predicted position: 1e-8 mas. The reference is good to about 1e-10 of the semimajor axis (at most 2e-9 mas here); times are
  passed as days, so rounding is far smaller. Per-CCD Gaia errors are of order 0.1 mas, and every wrong version below moves some
  point by more than 0.01 mas.
- Whitened residuals: 1e-8 mas / σ_eff. Log density: the same error propagated, Σ|r| × 1e-8/σ_eff, plus 1e-12 of its size.
- VOTable: times to 1e-10 d (a double near MJD 58000 is spaced 7e-12 d); other values to 1e-12 relative (`float` columns are
  single precision in the file, and the expected values are rounded to single precision too).

## Wrong versions that must be rejected

Each is made by altering what virgil is given so that it returns what that wrong code would, and the same check must fail.

| wrong version | how |
|---|---|
| sine and cosine of the scan angle swapped | θ → 90° − θ |
| scan angle negated | θ → −θ |
| photocentre moving with +`phot_scale` | `phot_scale` → −`phot_scale` |
| parallax sign flipped | ϖ → −ϖ |
| years of 365 d | μ → μ × 365.25/365 |
| proper motion's epoch taken from the orbit | offset + μ × (data `t_ref` − orbit `t_ref`)/365.25 |
| jitter added linearly to the error | errors σ + s |
| ascending node rotated by 180° | Ω → Ω + 180° |
| sense of rotation reversed | i → 180° − i |

Added after review of the first results. For positions alone, Ω + 180°, ω + 180° and −`phot_scale` are one and the same wrong
version (each negates the orbit's offset on the sky), so those rows pin one overall sign between them, not three. Reversing the
sense of rotation is not such a sign flip and is an independent control. The jitter control replaces the errors, the residuals
and the log density one at a time, and each must be refused by its own assertion.

## Roots

`from_votable` rests on the published file layout: `standards`. The model and likelihood checks and the
controls take their signs from the Gaia documentation and their values from closed forms: `mathematics` and `standards`. The
reference's self-check and the import guard: `mathematics`. The refusals of the constructor and of `from_votable`: `self-consistency`.

## Added after the independent review

These follow the review of the pull request, so they were chosen after the first results.

- `term`: the term with a fitted jitter reports `has_log_norm` and the one without does not (`fit` uses it to decide whether to
  add the normalization), and the plain term's `loglike` is compared with the reference's log density as well as the jittered
  one's.
- Transit ids in the test file are 64-bit integers near 1e17 that differ by 1, as real ids do, so that reading them through a
  float would merge distinct transits.
- The `multipeak` and `blended` warning is documented for a kept transit, so flagging only dropped transits must not warn.

## Not covered

- Use of the term inside `fit`, or `numpyro_model`.
- Gradients.
- Unbound orbits.
- A real DR4 file: `from_votable` is read on a file the test writes.
- The convention for the node on its own. A node turned by 180° and a flipped `phot_scale` sign cancel in this observable, so
  these checks would not see the two together: the node convention rests on `KeplerOrbit`'s own tests.

Change of labels, after the runs (no check, value or limit changed): the two refusal tests have the root `self-consistency`. They check which inputs virgil refuses, which is documented behaviour; the numerical and reader checks keep their roots.
