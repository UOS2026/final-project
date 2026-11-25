# Stage 11 results note: synthetic training data and teacher distillation (validation only)

Written 2026-11-25 14:35 by the '데이터 구조 (fork)' session. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
Code is in `scripts/run_stage11_synth.py` and `ubai/s11_cpu.sbatch`.

## Setup

Everything is fit on the imputed training rows of the seed only, using F3 with MICE-clip or MissForest.

- **Generators:**
  - class-conditional TabDDPM-style diffusion (`diffusion_tab.TabDDPM`);
  - Gaussian copula per class;
  - Gaussian jitter: a training row plus 0.1 × column-sd noise;
  - mixup, with λ ~ Beta(0.4, 0.4).
- **Labels for the synthetic rows:**
  - **gen**: the generator's own label, the stage-6b design;
  - **teacher**: P(ASD) from a teacher ensemble (CatBoost + RF + XGB + LR) fit on the real training rows only. This is MUNGE / model compression (Bucilă et al., KDD 2006). Soft labels become two weighted copies of each row.
- **Size:** 1× or 5× the 222 training subjects.
- **Students:** CatBoost, RF, ET, XGB, LGBM and LR, with the learning-curve hyper-parameters. The boosters early-stop on validation, as in stage 3.
- **Reference ("none"):** the same students on the real rows only.

## Results

"Ensemble" is the plain average of the 6 students.

| variant | ensemble val AUROC | vs none | seeds better |
|---|---|---|---|
| none (real rows only) | .684 ± .016 | — | — |
| teacher alone (CatBoost + RF + XGB + LR) | .679 ± .014 | | |
| **diffusion, teacher labels, ×5** (best) | .686 ± .021 | +.001 (p = .79) | 4/5 |
| mixup, teacher labels, ×1 | .684 ± .023 | ±.000 | 3/5 |
| copula, teacher labels, ×5 | .683 ± .015 | −.001 | 2/5 |
| diffusion, generator labels, ×1 | .683 ± .024 | −.002 | 2/5 |
| mixup, generator labels, ×5 | .670 ± .015 | −.015 (p = .06) | 1/5 |
| diffusion, generator labels, ×5 | .669 ± .018 | −.016 (p = .04) | 0/5 |
| jitter, generator labels, ×1 / ×5 | .661 / .662 | −.023 / −.022 | 1/5 |

- **Generator labels hurt.** The more synthetic rows, the worse the result: up to −.023 (stage 6b saw the same).
- **Teacher labels lift the weaker single models up to the teacher's level** but not beyond it. Examples:
  - XGB .663 → .682 (copula ×5);
  - LGBM .668 → .684;
  - CatBoost .684 → .676–.679, which goes down.
  - The 6-student ensemble stays at .683–.686, the same as without synthetic rows.
- **Why.** Distillation copies the teacher's function into new regions of feature space. It cannot add information the 222 real subjects do not contain.
- **Use for the final report.** A distilled single XGB / LGBM reaches ensemble-level AUROC (.68). That is useful only if one compact model is wanted.

## Files (final/results/)

`s11/s11_{miceclip,missforest}.csv` and `*_preds.pkl` (validation probabilities only; no OOF). The keys have feat `F3|<generator>|<labels>|x<ratio>`, or `F3|none`.
