# The 15 survivors of the October 2026 mutation run (VR-1, V07)

Source: the one-off run of 116 hand-written mutants at virgil `0c1be69` (2026-10-18), 99 killed and 15 survived
(`trust/mutation/report.md`, `results.json`; untracked, not copied here). Mutation testing is not part of VR-1 and
no mutant was generated or run for this table. Each survivor marks behaviour no test checked. Target code and
tests were checked at the VR-1 tag `TAG = 1ef68e715b90675cc8018523470a8a81d8d89115` (virgil 0.4.2).

The October results hold each mutant's description but not its diff, so the behaviour in each row is the one the
description names, found in virgil's documentation and in the OIFITS2 standard (Duvert et al. 2017); virgil's
source was opened only to locate the function a description refers to (M34, M69, M27). New tests are in
`tests/test_october_survivors.py`; each expected value comes from a file written here and read back with astropy,
from a definition (a square root, degrees to radians), or from external code (jaxoplanet's own positions).

| Mutant | Node | Behaviour that was unchecked | Outcome |
|---|---|---|---|
| M09 | `read_oifits` | A phase column with no `TUNIT` is read as degrees (the standard's unit), not radians | test added: `test_a_phase_column_without_a_unit_is_read_as_degrees` (with the radians branch, `test_a_phase_column_in_radians_is_left_alone`) |
| M10 | `vlti_oidata` | `sigma_cp_deg` is in degrees and `d_phi` is stored in radians | test added: `test_vlti_closure_phase_errors_given_in_degrees_are_stored_in_radians` |
| M108 | `read_oifits`, `OIData` | Closure-phase legs under another `INSNAME` with identical wavelengths reuse the visibility rows | test added: `test_legs_under_another_insname_with_equal_wavelengths_reuse_the_visibility_rows` (`kind="check"`, in `tests/test_october_survivors.py`); also covered since 2026-10-20 by the regression test of the same name in `tests/test_oifits_leg_matching.py` (c524d84), which `V06` does not count as node coverage. Without the fallback the reader warns and appends three flagged samples at the legs' own coordinates, so the data hold six samples, not three; the new test fails on the warning and on the baselines. |
| M109 | `read_oifits`, `OIData` | A visibility stored as baseline (2, 0) is found for triangle leg (0, 2) | test added: `test_a_reversed_visibility_baseline_matches_its_triangle_leg` (`kind="check"`: without the reversed lookup the reader warns about an unmatched leg and does not link the reversed row to the triangle's frame, here a row 20 s later; the closure phase itself is the same either way, since the leg's own sample is always added); also covered since 2026-10-20 by the regression test in `tests/test_oifits_leg_matching.py`. |
| M111 | `imaging.clean` | Pixels whose flux cannot change the model are dropped from the CLEAN search, so the gradient stays finite | test added: `test_clean_is_finite_and_descends_on_an_even_grid_with_four_telescopes` (`kind="check"`, tier A, one grid: 34 pixels, four telescopes: finite chi2, falling at each iteration; about a second); also covered since 2026-10-20 by `tests/test_clean_finite.py::test_clean_is_finite_at_every_size_that_failed_with_four_telescopes` (tier B, slow, every even size from 34 to 68). The new test checks finiteness and descent, not recovery of the scene. |
| M27 | `Image`, `Image.from_model` | Bilinear resampling keeps row 0 North: a pixel North and West of the centre renders North and West (`render`, centroid to 1e-9), and its `from_model` resampling has the phase of a point at (-2, 3) mas from `crosscheck.sky` | test added: `test_a_northern_pixel_is_resampled_to_the_northern_rows` |
| M34 | `mask_transfer`, `amigo.load_oi_data` (`virgil.coverage.ami_grid_record`, the node that has the rotation, has its own graph node since October) | `ami_grid_record(rotation_deg=θ)` places the grid by the documented rotation, `(0, 1)` going to `(sin θ, cos θ)` | already covered by `tests/test_042_data_gains_angles.py::test_ami_grid_record_and_amigo_mixed_disco_validation_and_projection` since 2026-11-15, which asserts `err_rot_uv < 5e-14` between the 25° record and the 0° record rotated by that matrix; a grid rotated the other way differs from it by far more than that. Passes at `TAG`. The second reader notes that this test asserts the rotation of `ami_grid_record` only, not a rotation path of `amigo.load_oi_data`. |
| M61 | `OIData` | Absolute phases (`cp_flag=False`) are arg V, not arg V* | test added: `test_absolute_phases_are_arg_v_not_its_conjugate` |
| M69 | `OIData.cp_noise` (the test goes through `virgil.likelihood.model_loglike`) | The closure-phase Gaussian normalisation scales with σ per independent phase (four telescopes: three per frame). October's offset tests compared differences of log-likelihood, where a normalisation constant cancels | test added: `test_the_closure_phase_normalisation_scales_with_one_power_of_sigma_per_independent_phase` |
| M71 | `OIData` | V² data with `vis_mode="amp"` become \|V\| = sqrt(V²) | test added: `test_v2_data_in_amplitude_mode_are_the_square_root` |
| M72 | `OIData` | The error in amplitude mode is σ_V² / (2 \|V\|) | test added: `test_v2_errors_in_amplitude_mode_propagate_linearly` |
| M73 | `OIData` | Amplitude errors in `vis_mode="v2"` carry the factor 2 (variance 4A²s² + 2s⁴) | test added: `test_amplitude_errors_in_v2_mode_carry_the_factor_two` (exact formula at non-tiny errors, A = 0.9, 0.5 and s = 0.05, 0.08, so a missing factor 2 or a missing 2s² term fails). Also covered since 2026-11-15 by `tests/test_042_data_gains_angles.py::test_042_oidata_vis_mode_logamp_and_v2_conversions`, which asserts the same formula to 5e-15; the new test repeats it at other inputs. |
| M83 | `read_oifits` | Non-finite values or errors are flagged although `FLAG` is unset | test added: `test_non_finite_values_and_errors_are_flagged_without_a_flag_bit` |
| M91 | `read_oifits` | `TIME` (seconds) is compared as seconds when frames are grouped: rows 1 s apart are one frame, rows 120 s apart are three | test added: `test_row_times_in_seconds_are_compared_in_seconds_when_grouping_frames` |
| M95 | `KeplerOrbit` | jaxoplanet's ω is the primary's (the secondary's plus 180°), and jaxoplanet's own positions through the documented axes are the textbook secondary positions | test added: `test_the_jaxoplanet_bridge_carries_the_primarys_omega_and_its_own_positions` (omega 40° and 200°; also `from_jaxoplanet`: all six elements, through the positions of the round-tripped orbit) |

Counts: 14 mutants have a new test (M09, M10, M27, M61, M69, M71, M72, M73, M83, M91, M95, M108, M109, M111), 1 already covered
(M34), 0 gone, 0 findings. M73 is counted among those added and is also covered by the
November test. All 15 target functions exist at `TAG`.

## Limits of this table

- No mutant was run, so no new test has been shown to fail under its mutant. Each test is checked against the
  behaviour the mutant's description names (reviewed by a second reader against the descriptions, since
  `results.json` holds no diffs).
- One observation, not a finding at `TAG`: M69's test relies on virgil's documented correlation of closure phases through shared baselines.
- M95 needs jaxoplanet 0.2.0 (`virgil-astro[orbits]`); the test imports it directly and errors without it (no skip).
