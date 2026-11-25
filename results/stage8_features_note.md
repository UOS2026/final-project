# Stage 8 results note: IQ test-type z-scores, site target encoding, privileged SRS feature (validation only)

Written 2026-11-25 13:50. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
Code is in `scripts/run_stage8.py` and `ubai/s8_cpu.sbatch`. Each variant is F3 plus the new columns. The models are the stage-3 CPU grid with MICE-clip / MissForest / none, 65 configurations per seed.

The variants (every statistic comes from the training split only):
- **iqz.** FIQ / VIQ / PIQ z-scored within their IQ test type, because sites use WASI, WISC-IV, WAIS-III, DAS-II and others.
- **siteTE.** Smoothed site target encoding, with m = 10. Training rows get 5-fold out-of-fold values.
- **srshat.** Learning using privileged information. The SRS total (observed for about 1/3 of ASD and TC subjects) is only a training **target**: a ridge regression from F3 to SRS, fit on training rows with SRS, gives a predicted-SRS feature (out-of-fold for training rows). SRS is never an input. Even so, it touches a column the team excluded, so the team must decide before it is reported.

| variant | plain avg val AUROC | acc | vs base | seeds better |
|---|---|---|---|---|
| F3 (base, same configurations) | .681 ± .018 | .630 | — | — |
| + iqz | .679 ± .014 | .632 | −.002 (p = .46) | 2/5 |
| + siteTE | .683 ± .016 | .621 | +.002 (p = .69) | 3/5 |
| + srshat | .684 ± .017 | .630 | +.003 (p = .054) | 4/5 |
| + all three | .682 ± .013 | .623 | +.001 (p = .85) | 3/5 |

- Every change is within ±.003 of the base, for every model family. None helps meaningfully.
  - Test-type IQ scaling adds nothing, because trees already split IQ within test type and site.
  - Site target encoding repeats what the site one-hot already gives.
  - The SRS feature carries little beyond the label: SRS is observed for only about 64 training subjects.
- Together with stages 6–7 (diffusion, graph diffusion) and the saturated grand ensemble, this points the same way: with 222 labelled subjects and phenotypic inputs, validation AUROC tops out at about .68–.69.

## Files (final/results/)

`s8/s8_{miceclip,missforest,none}.csv` and `*_preds.pkl` (validation and OOF probabilities)
