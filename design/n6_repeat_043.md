# N6 repeated for virgil 0.4.3: where the two summaries go

Ben ruled on 2026-12-24 that the N6 noise check is run once more at the final 0.4.3 release commit R, with the same
criteria (`3ea65eb1997b3ede5d51e2357d0eb8eec49e7161`), harness (`d370c7fca05a1349575cfb3fb686623584c197ae`) and seeds
(`--seeds real`). Both results are kept, whatever the second says. The criteria file is not edited. The coordinator
arranges the run.

## Keep the first run

On the pin branch, before the new summary is written:

```bash
git mv trust/campaigns/n6_noise.json trust/campaigns/n6_noise_run1_fdcee744.json
shasum -a 256 trust/campaigns/n6_noise_run1_fdcee744.json
# 9418b82107c1fc5a151462ab75b84d13d80a07a7f2ca744615eef62ff23b717f
```

No test reads it or calls `stamp_campaign` on it: its record would carry virgil fdcee744 and fail the pin.

## Add the second run

Put the output of `n6_noise.py aggregate`, byte for byte, at `trust/campaigns/n6_noise.json`, which
`tests/test_n6_campaign.py` reads. Then, by outcome:

- the same three seeds fail: the tests pass unchanged; say in the docstring that this is the run at R;
- other failures: change the guard's seeds and the expected-failure reason;
- it passes: remove the strict expected failure, change the guard, and give F41 (open until the fitter fix) `pending`
  or a new test in its place.

In F41 and on the method page, which say the check was run once, record the repeat and Ben's ruling, and name both files.

Push, and only then dispatch `tests.yml` for the evidence. Test edits need VR-1 freeze rows and a second reader before
they reach main, and no existing file changes on main between `vr1-freeze` and `vr1-results`.
