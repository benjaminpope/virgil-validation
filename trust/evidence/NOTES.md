# Evidence notes: virgil 0.4.3

Both files name virgil `65c80a0a4cdc3bc7c48c237a1624a74835c4dea3` (the 0.4.3 release commit, release-0.4.3), and were
fetched with `scripts/fetch_ci_evidence.sh --commit` as in docs/method/index.md.

| File | Run | Commit of this repository |
| --- | --- | --- |
| `latest.jsonl` | validation run [52480855643](https://github.com/benjaminpope/virgil-validation/actions/runs/52480855643), manual, whole suite | `a8cadd6fc61cd4af3288cccb78aad451f761bd9a` |
| `virgil.jsonl` | virgil run [52489354407](https://github.com/benjaminpope/virgil/actions/runs/52489354407), manual, full tier | |

`scripts/check_evidence_pin.py --release --expect 65c80a0a4cdc3bc7c48c237a1624a74835c4dea3` passes.

Later commits on this branch change the ledger (F48), the generated pages and these files, and renumber the SVI finding: F42 in this evidence
and in the virgil v0.4.3 release notes is now F47 (its test keeps the name `test_f42_...`; only its comment,
docstring and xfail reason changed).

## Not in the evidence

Tests that skip in CI: those needing local data (AI Sco INSPIRING, Track B), and campaigns not yet run. The AI Sco tests
of `tests/test_postagb_vlti.py` also fail where the data exist, because `scripts/postagb_noise.py` calls
`virgil_vlti.to_oidata` without `insname`.
