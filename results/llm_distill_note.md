# LLM teacher and distillation pilot (validation only, leak-free)

Written 2026-11-29. All numbers are **validation** AUROC, mean ± sd over seeds 0–4. **No test numbers.**

| | |
|---|---|
| Code | `scripts/llm_distill.py` (`make` builds the records, `eval` scores them) |
| LLM scores | `results/llm_distill/llm_scores.csv` (row, p = 0–100) |
| Results | `results/llm_distill/llm_distill_val.csv`, `llm_distill_preds.pkl` |

## 1. What was done

1. **Records.** Every subject became one anonymised English line. It holds only clinically readable notebook inputs:
   - sex, age, handedness (category and Edinburgh score);
   - FIQ, VIQ, PIQ as values only;
   - WISC-IV index scores, BMI;
   - head motion (mean FD, % of frames above 0.2 mm).

   Left out: site, IQ test names, row and subject ids, QC ratings, eye status and every label-side column. Fields that were not recorded are simply omitted.
2. **Leak-free cells.** Cells were blanked with the leak-free rule, using the union of the cells flagged on the five seeds' training rows (55 site × column cells). This gives one record per subject for every seed. The union only removes information.
3. **Shuffling.** Records were shuffled and given random ids (`P1000`–`P9999`), so row order and ids carry nothing.
4. **Zero-shot rating.** The LLM teacher was Claude, run as eight Claude Code subagents with 139 records each. The model was not pinned; it was inherited from the session.
   - Each subagent got the instructions and its batch file only. It was told that roughly half the participants are ASD, and to rate each record 0–100 from general medical knowledge.
   - It saw no labels and no examples. It was not allowed to open any other file, use the web or run commands.
   - **All eight used exactly two tool calls** (read their batch, write their scores), so they could not have seen the data file or its labels.
5. **Evaluation.** Per seed, on validation rows. The uses of the score were fixed before the scores were seen:
   - the score alone;
   - a **distilled student**: gradient boosting fit on the 222 training rows to reproduce logit(score) from the leak-free features (it needs no LLM at test time);
   - **knowledge distillation** with the labels: the quadratic-IQ GLM fit to .5 × label + .5 × score;
   - the GLM with the score as an eighth input;
   - one more vote in the fixed rank averages.

## 2. Results

| model | val AUROC | vs S + T + H | per seed |
|---|---|---|---|
| **LLM alone, zero-shot (no labels)** | **.649 ± .022** | −.036 | .641 / .683 / .660 / .634 / .628 |
| distilled student (boosting on features → LLM score) | .671 ± .034 | −.014 | .648 / .726 / .673 / .669 / .640 |
| quadratic-IQ GLM (reference) | .675 ± .051 | −.011 | .620 / .729 / .644 / .728 / .651 |
| GLM, soft labels .5 label + .5 LLM | .672 ± .049 | −.013 | |
| GLM + LLM score as a feature | .661 ± .046 | −.024 | |
| S + T (GLM avg + pattern + RF, 1/3 each) | .680 ± .035 | −.005 | .638 / .697 / .655 / .727 / .683 |
| S + T + LLM (1/4 each) | .681 ± .029 | −.004 | .641 / .704 / .668 / .714 / .678 |
| S + T + H (1/4 each; H = site-hierarchical model) | .685 ± .034 | — | .644 / .707 / .658 / .726 / .691 |
| S + T + H + LLM (1/5 each) | .686 ± .029 | +.001 (p = .86) | .647 / .712 / .671 / .715 / .684 |

On all 1,112 subjects the zero-shot score has AUROC .660. That needs no fitting, so the number is not optimistic.

**What the LLM used** (Spearman ρ of its score with each input; the input's own AUROC in brackets):
- FIQ −.60 (.61 for low FIQ)
- mean FD +.55 (.62)
- VIQ −.52, PIQ −.50
- |VIQ − PIQ| +.42 (.57)
- male +.32 (.53)
- age −.12, handedness score −.10

So it rated low IQ, more head motion, an uneven IQ profile and male sex as ASD-like. These are the known correlates, in their known directions.

**Noise.** The batch means are 49–53. AUROC within a batch ranges from .57 to .75 (139 subjects each, SE about .05).

## 3. Reading

- **The LLM knows something real.** With no labelled example it reaches .65, which is more than expected (.55–.60). It is above the hand-written clinical-prior model (.585, `clinical_priors_note.md`). The difference is head motion: the LLM uses "ASD participants move more in the scanner", which the clinical model left out as a confound.
- **Distillation works as a compression, not as an improvement.**
  - The student reproduces the teacher from the features and even beats it: .671 vs .649. It smooths the batch-to-batch rating noise.
  - It stays below the GLM trained on the labels (.675).
  - Soft-label distillation (.672) and the score as a feature (.661) do not beat the plain GLM.
- **In the ensemble the LLM adds nothing**: +.001 to S + T + H, +.001 to S + T. Its knowledge (IQ, motion, sex) is what the 222 labelled subjects already teach the models.
- This matches the earlier conclusions: the limit is the information in the inputs, not the model. An LLM can only bring prior knowledge. The knowledge that matters for ASD is behavioural, and in ABIDE that is the label.
- **For the report**, one sentence is enough: "a zero-shot LLM rating of the leak-free records reaches val AUROC .65 without labels, using IQ, head motion and sex in their published directions; distilling it into a small model gives .67, and adding it to the ensemble changes nothing (+.001)."

## 4. Limits

- One rating pass with integer ratings. The model version was not pinned and the ratings are not exactly reproducible. The evaluation is reproducible from the saved scores.
- The records are regenerated deterministically by `llm_distill.py make` (seed 2026). They are not committed.
- The union of the leak-free cells over seeds is slightly stricter than each seed's own rule.
