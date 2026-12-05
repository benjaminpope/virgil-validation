# Evidence notes: virgil 0.4.2 release candidate

Both files name virgil `1ef68e715b90675cc8018523470a8a81d8d89115` (the frozen 0.4.2 RC, release-0.4.2 head, virgil#557).
`scripts/check_evidence_pin.py --release --expect 1ef68e715b90675cc8018523470a8a81d8d89115` passes.

## `virgil.jsonl`

Ingested from virgil's run 47026886340 (full tier; green on attempt 2, the one failure of attempt 1 being a time-limit trip
on the slow x64=0 py3.12 shard 6/9, which passed on rerun and is not part of this file). The release branch skips the
`x64-evidence` join job, so the six `junit-ubuntu-latest-py3.12-x641-shard{1..6}of6` artifacts (all attempt 1) were joined
locally with virgil's `.github/scripts/join_junit.py` and ingested with `scripts/ingest_virgil_evidence.py`. 144 records, all passed.

## `latest.jsonl`: which machine produced which rows

Its header is the Pro's tier A run (`-m "not slow"`), and rows are replaced per test node by the Air runs below.
Two machines, same virgil commit, clean trees (`validation_dirty: false` everywhere).

| Rows | Machine | vv commit | Notes |
| --- | --- | --- | --- |
| tier A, 1933 rows | M1 Max "Pro" (64 GB, macOS 26), dispatched with rjob | `e6bca5b8` | Reproduced by a second Pro run. Five tests failed there for lack of local data or a stale docs page; their rows are replaced below. |
| `test_trackb_astrometry.py::test_every_comparable_epoch_has_a_valid_covariance` and the three `test_postagb_*` tests (`test_hole_scale_*`, `test_binary_none_*`, `test_field_mas_*`) | MacBook Air (local data present) | `e6bca5b8` | Data-absent on the Pro (Track B and Zenodo FITS under `~/data`); 4 passed on the Air. |
| tier B subset (F30, F35, F32 (a), F36 xfail, two position_cells jitter tests) | MacBook Air | `e6bca5b8` | Selected tier B tests only, not the whole slow tier. |
| `test_docs_links.py::test_findings_page_is_the_ledger` | MacBook Air | `0d3c41f9` | The Pro's `e6bca5b8` run saw a stale `docs/method/findings.md`; regenerated since, passes. |
| F29 tests (`test_f29_*`, `test_radio_fit_staged_nuisances_recovers_gains_*`) | MacBook Air | `0d3c41f9` | F29 flipped from a strict xfail (XPASS at the RC) to a check after the Pro's run. |
| `tests/test_m87_rings.py` and `tests/test_campaign_stamp.py`, 19 rows | MacBook Air | `b7079323` | After the `requires=` exclusion below; the M87 ring-feature test skips on this virgil. |

The Air's rows after `e6bca5b8` come from tests, docs and a campaign summary that changed later (tier B / docs / ledger
only, no `src/` change), which is why the vv commits differ; `check_evidence_pin.py` requires one virgil commit, not one
vv commit.

## Not in the evidence

- The slow tier (tier B) is not run in full: only the subset above. The full slow tier and the OzSTAR / campaign tiers
  are not part of this file. The Toeplitz G2 verdict (OzSTAR job 22215780, virgil 4ac766ed) is recorded in
  `docs/alma_conventions.md` and `design/toeplitz_reexam_042.md`; its src tree is identical to the RC's.
- M87 stage 1 (`trust/campaigns/m87_stage1.json`, criteria `e6e4039d` unchanged, summary untouched from main's
  96631b9 run) is main-only and not evidence for 0.4.2: it tests `virgil.metrics.ring_features`, which 0.4.2 does not
  ship. The exclusion is keyed to the feature, not the release name: `stamp_campaign(summary, requires="virgil.metrics.ring_features")`
  skips the test when the installed virgil lacks the attribute; where it exists a stale summary is still stamped with its own
  commit and fails `check_evidence_pin.py --release` (both branches are tested in `tests/test_campaign_stamp.py`).
- Supporting note, not evidence: a rerun of `scripts/m87_stage1.py` at the RC (scratch, not committed) left the X arm
  (`crosscheck.ring_extraction`, 1a vs Table 1: 44.18 / 43.40 / 41.04 uas) unchanged to the digit; it had no V arm because
  `ring_features` is absent. The committed summary is main's, byte-for-byte.
