# Ablation: the final RF without the IQ test-type columns (validation only)

Written 2026-11-27. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers.**
Code: `scripts/run_ablation_testtype.py`. Raw: `results/ablation_testtype/ablation_testtype_{val,summary}.csv`.

## Why

`FIQ/VIQ/PIQ_TEST_TYPE` are notebook inputs, but at some sites the IQ test depended on the diagnosis:

| site | test | ASD | TC |
|---|---|---|---|
| UCLA_1 | WISC-IV (full) | 36 | 1 |
| UCLA_2 | WISC-IV (full) | 10 | 0 |
| UM_1 | DAS-II (VIQ / PIQ) | 10 / 11 | 0 |
| SBL | GIT (VIQ / PIQ) | 8 | 0 |
| TRINITY | WISC-IV | 6 | 0 |

An RF on the test-type one-hots alone gives validation AUROC .585 (site alone .499, both .610), so the columns
are a weak shortcut inside the official inputs.

## Result

The final RF recipe is used: F3 + IQ-deviation features, MissForest, 1000 trees, leaf 5, sqrt, max_samples .5, entropy.
The `full` row reproduces `models/final_rf/index.csv` exactly.

| variant | features | val AUROC | acc | vs full | p | seeds lower |
|---|---|---|---|---|---|---|
| full (final RF) | 168 | .680 ± .026 | .631 | — | — | — |
| no test-type one-hots (34 columns), MISS_ flags kept | 134 | .658 ± .031 | .621 | −.022 | .037 | 5/5 |
| no test-type one-hots and their 3 MISS_ flags | 131 | .655 ± .030 | .615 | −.025 | .006 | 5/5 |

Per seed: full .661 / .656 / .670 / .717 / .698; no test type .644 / .630 / .635 / .703 / .662.

## Reading

- The final RF does use the test-type columns: without them it loses .025 on every seed. Its gain over the
  baseline (.638) shrinks from +.042 to +.017.
- Not all of this is a shortcut. The test type also says how to read the IQ score (different tests, norms and
  age ranges: WISC for children, WAIS for adults). This ablation cannot separate the legitimate part from the
  diagnosis-dependent part.
- The baseline MLP gets the same columns, so the course comparison stays like for like. The columns are allowed
  by the notebook (§4 lists them as inputs).
- Suggestion for the report: keep the final model as specified, and state this sensitivity number next to it
  (".680 with all notebook inputs, .655 without the IQ test-type columns").
