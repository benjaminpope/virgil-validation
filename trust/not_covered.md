## Outside the trust graph

- **harmonix's maps.** Only virgil's wrapper is checked here; the maps are
  harmonix's to validate.
- **AMIGO DISCO mode bases.**
- **Coarse-to-fine uv cut (innovation register B4).** Each level of a multi-resolution radio fit cuts the uv data to its
  grid's Nyquist radius. Experimental in virgil's `design/radio_imaging_innovations.md` (no precedent found, not yet
  built), so there is nothing to validate yet: not yet validated. B4's published parts are now independently checked here:
  the multi-scale CLEAN cold start (`tests/test_alma_clean.py`, `tests/test_radio_trust_casa.py`) and three-stage
  calibration-nuisance plus image fitting (`virgil.radio.fit_staged_nuisances` / `StagedFit` in
  `tests/test_042_lcurve_ensemble_radio.py`, with Stage 3's `kkt_report` nuisance normalization, finding `F29`, fixed in virgil#793).
- **Non-scientific, CLI, plotting, and legacy surfaces.** Plotting helpers (`virgil.plotting.*`, matplotlib styling `STYLE`),
  command-line entry points (`virgil.pipeline.cli`), the deprecated `oifits_implaneia` compatibility shim
  (`virgil.legacy.oifits_implaneia.*`), static scalar/tuple constants and schema/tolerance registries (`GAIN_GROUPS`,
  `OFFSET_GROUPS`, `KINDS`, `KKT_TOL`, `BAND_TOL`, `KKT_W_TOL`, `NUISANCE_TOL`, `EPS_PRIOR`, `DELTA`, `FLAG_RANGE`,
  `NIRISS_AMI_HOLES`, `VLTI_UTS`, `SCHEMA`, `CHECKS`), and exception classes perform no independent scientific calculation
  and are intentionally excluded from `trust/graph.yml`.
- **Multimodal posteriors.** The simulation-based calibration of `numpyro_model`
  (SBC v2) uses a 0.5 mas measurement of the companion's position in its low-signal
  regime, which removes the multimodality of the position posterior (without it,
  chains did not mix between the likelihood's lobes). SBC therefore says nothing
  about posteriors with several modes, and its results do not transfer to them.
  Whether the grid search and fit find the right mode is a separate check, the
  cold-start campaign (`design/coldstart_pull.yml`).

To ask for any of these, or anything else, [open an
issue](https://github.com/benjaminpope/virgil-validation/issues) naming the
model or function, the independent result it should match, and the precision
you expect.
