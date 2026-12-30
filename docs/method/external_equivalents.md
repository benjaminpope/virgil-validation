# External equivalents for textbook formulas

VR-1 package V22 (core track). A formula that one agent transcribed from a textbook is better
evidence once code written by other people computes the same numbers. This page records, for each
visibility model and spectrum that [`design/external_equivalents.yml`](https://github.com/benjaminpope/virgil-validation/blob/main/design/external_equivalents.yml)
matches to such code, the package's conventions as its documentation states them, and what the
comparison in [`tests/test_external_equivalents.py`](https://github.com/benjaminpope/virgil-validation/blob/main/tests/test_external_equivalents.py)
checks. Every comparison has a wrong-mapping control that must fail. The mappings were written from
virgil's documentation (docstrings) and from the packages' documentation, not from virgil's source.

## How the matches were found

`scripts/match_external.py` matches the name and first documentation line of every `formula` node
(V20's sort, `trust/node_kinds.json`) against a committed table of regular expressions, and writes
every candidate and every unmatched node to `trust/external_candidates.json`. A candidate is not a
result: the node's disposition (matched and tested, cited, neither, or extended track and not
attempted) is in the `nodes` section of the table.

## Pinned conventions

| Package | Callable | Convention | virgil node |
| --- | --- | --- | --- |
| eht-imaging | `Model.add_disk(F0, d)` | `d` is the **diameter** in radians; V = 2 J₁(x)/x with x = π d q | `cvis_uniform_disk` (diameter in mas) |
| eht-imaging | `Model.add_ring(F0, d)` | `d` is the ring **diameter** in radians; V = J₀(π d q) | `ThinRing` (radius in mas) |
| eht-imaging | `Model.add_thick_ring(F0, d, alpha)` | a thin ring convolved with a circular Gaussian of FWHM `alpha` | `ThinRing` with `blur_fwhm` |
| PMOIRED | `ud` | uniform-disk diameter in mas | `cvis_uniform_disk` |
| PMOIRED | `ud = 0`, `f`, `x`, `y` | a point component; `x` East and `y` North in mas; V normalised by the total flux | `cvis_binary` |
| PMOIRED | `diam`, `thick` | a ring; `thick` is the fractional thickness and its smallest is 1e-5 | `ThinRing` |
| PMOIRED | `diamin`, `diamout`, `profile` | an annulus (diameters, mas) with a radial `profile`: a formula in `$R`, the radius in mas; `Nr` radial nodes (set to 3000 here) | `RadialPowerLaw` |
| PMOIRED | `az ampN`, `az projangN` | the N-th azimuthal harmonic, amplitude and phase in degrees | `cvis_radial_dirac_delta_modulated` (North through East) |
| astropy.modeling | `BlackBody(temperature)` | returns B_ν; B_λ = B_ν c/λ² through `u.spectral_density` | `BlackBody` (F_λ ratio) |
| astropy.modeling | `Gaussian1D(amplitude, mean, stddev)` | standard deviation, not FWHM: stddev = FWHM / (2√(2 ln 2)) | `GaussianLine` |
| astropy.modeling | `Lorentz1D(amplitude, x_0, fwhm)` | full width at half maximum | `LorentzianLine` |

## Controls

| Comparison | Wrong mapping that fails |
| --- | --- |
| `cvis_uniform_disk` vs eht-imaging and PMOIRED | the diameter halved or doubled (radius read as diameter) |
| `cvis_binary` vs PMOIRED | East and North swapped; the offset sign flipped; the flux ratio inverted |
| `ThinRing` vs eht-imaging and PMOIRED | the radius halved or doubled; `blur_fwhm` read as a standard deviation (against `thick_ring`) |
| `RadialPowerLaw` vs PMOIRED | the sign of the index flipped; the index ignored |
| `cvis_radial_dirac_delta_modulated` vs PMOIRED | the phase of the harmonic reversed in sense |
| `BlackBody` vs astropy | B_ν used where F_λ is meant |
| `GaussianLine` vs astropy | FWHM passed as the standard deviation |
| `LorentzianLine` vs astropy | the full width passed as twice its value |

## Not matched

`cvis_limb_darkened_disk` and `LimbDarkenedDisk` are cited, not compared: oimodeler, the only
installed-or-installable candidate, is not in the V22 environment. `GaussianRing`, `Gap`,
`multipole_disk_cvis`, `Cone`, `FlaredDisk` and `EllipticalLimbDarkenedDisk` have neither a package nor an outside source
here (some have comparisons from earlier work: see the table's `reason` fields). The inference,
imaging and metrics helpers are the extended track and are listed as such, not attempted.

astropy is not a root of trust in the registry (`ROOTS`), so its tests are marked with the root
`golden:astropy` (listed in `trust/golden.yml`: values produced by astropy, counted with the other golden sources as one root); adding an astropy root would be a registry change outside this package.

## Masking coverage against dLux

`tests/test_coverage_orbit_external.py` checks `virgil.coverage.nrm_oidata`
against dLux images of the same mask: the baselines sit on the splodges, and
the V² and closure phases of a binary match the calibrated dLux values, with
the mask upright and turned by 37°.
