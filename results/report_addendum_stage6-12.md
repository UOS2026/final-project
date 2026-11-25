# Progress-report addendum: stages 6–12 (validation only)

Written 2026-11-25 by the '데이터 구조 (fork)' session for the session that owns `progress_report/`.
All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers.**
The user asked (11-25): "이번 보고서는 지금까지 내용만 반영해서 추가로 쓰고". So this covers only the finished stages 6–12, and later stages go to the final report.

## Numbers to report (source notes in `results/`)

| stage | approach | val AUROC | compared with |
|---|---|---|---|
| 6a | diffusion (CSDI-style MLP) imputer, 405 configs | .678 ± .025 | MICE-clip .679, MissForest .685 (same grid) |
| 6b | TabDDPM augmentation ×1 / ×2; SMOTE | .680 / .676; .668 | none .685 |
| 7 | graph Feature Propagation; graph-denoiser diffusion | .672; .663 | same config, MICE-clip .676 |
| 8 | IQ test-type z, site target encoding, SRS as training target | .679–.684 | base .681 |
| 9 | TabICL v2 average; SVM / GP / kNN / LDA / TabM | .676 ± .023; .640–.656 | — |
| 9 | Caruana selection on OOF; logit mean | .667; .681 | grand .685 |
| 10 | normative-model deviation z; QC-note flags | −.013 (p = .07); +.001 | base F3 .681 |
| 11 | synthetic rows, generator labels; teacher labels (distillation) | −.015 to −.023; ±.001 | same 6 students, real rows only .684 |
| 12 | fold bagging (5 OOF fold models) per config; ensemble | +.007 (CatBoost +.012); .687 (p = .086) | same config .684 |
| 12 | monotone-IQ GBMs; pairwise-rank XGB; spline GAM | −.010; .644; .656 | — |
| all | grand ensemble with everything pooled | .683–.686 | .685 ± .013 |

## Ready-to-paste LaTeX (about 7 lines in one column)

```latex
\paragraph{Q4: what else did not help.} Seven further rounds (validation only, inductive) stay
within $\pm0.01$ of the 0.685 ensemble or fall below it: a diffusion imputer (.678), TabDDPM
augmentation (.676--.680), graph Feature Propagation (.672), TabICL~v2 (.676), SVM/GP/kNN/LDA
(.640--.656), normative-model deviation scores ($-0.013$), synthetic rows with generator labels
($-0.015$ to $-0.023$) or teacher labels ($\pm0.001$), monotone IQ constraints ($-0.010$), and
OOF-based selection (Caruana, .667). Bagging the five OOF fold models helps single models
($+0.007$; CatBoost $+0.012$) but not the ensemble (.687, $p{=}0.086$). The limit is the 222
labeled subjects, not the imputer or the model.
```

Optional one-clause addition to the abstract, after the GRAPE sentence:
"diffusion, graph, in-context and distillation variants all saturate at 0.66--0.69."

Optional change to the plan (E1): "fold-bag the chosen single model (+0.007 on validation)".

## Where to find space (the PDF was full at 2 pages)

Suggestions only; the report owner decides.
- Q3's homophily list (four numbers) could shrink to "homophily lift is at most +0.027 (FIQ quintile)".
- The E4 line could drop "(low priority)".
