# Carbon re-audit of the V21 sample (2026-12-17)

Raw evidence for the "Re-audit by another model family" section of `../external_fairness.md`.

- `prompt1.txt` to `prompt4.txt`: the four prompts, one per batch of eight rows (digest order). They give the test ids, the repository and the column definitions only; our verdicts were withheld and Carbon was told not to open `trust/audit/`.
- `batch1.json` to `batch4.json`: Carbon's output, unedited (`agy --model gemini-4-carbon-high`, headless, one conversation per batch).
- `ids.txt`: row number and test id.
- `compare_verdicts.py`: matches Carbon's verdicts to ours (read from `../external_fairness.md`) and counts differing cells. Run from the repo root with `pyquick python3 trust/audit/carbon_reaudit/compare_verdicts.py`; it prints each differing cell and a per-row table.

Carbon read a checkout of `origin/main` at 5f55ab8ceb484a82204379ee3d871a6da008f1af with `trust/audit/external_fairness.md` deleted. Neither reader ran any test.
