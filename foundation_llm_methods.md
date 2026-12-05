# Tabular foundation models, in-context learners and LLM-in-the-loop methods (2023–2026): what actually runs offline (PyPI/GitHub only, CPU) for ABIDE-I phenotypic ASD-vs-TC classification

How this was verified (2026-12-04):
- **PyPI metadata:** pulled from the PyPI JSON API (`https://pypi.org/pypi/<pkg>/json`).
- **Package contents:** wheels and sdists were downloaded with `pip download --no-deps` into isolated folders. I inspected them by file listing, `grep` of the source, and the size and sha256 of each file.
- **End-to-end test:** TabPFN v1 was installed in a fresh venv (Python 3.13, `torch==2.5.1` from PyPI, scikit-learn 1.9.1). It ran on CPU only (2 threads, 7 GB RAM), using a checkpoint taken from PyPI.
- **Network limits of my sandbox:** its proxy blocked GitHub raw/API, figshare, the arXiv API and HuggingFace. Those hosts were therefore checked only through web pages or search results, not downloaded. The user's sandbox reportedly *can* reach GitHub.
- **Local test scripts:** `/home/claude/work/scripts/` (`pypi_meta.py`, `pypi_files.py`, `tabpfn_v1_test.sh`, `tabpfn_v1_run.py`, `pfn_bench.py`). Where a finding comes from my own run, the citation says "own sandbox run".

---

## Q1. Which tabular foundation models have weights obtainable without HuggingFace (PyPI wheels/sdists or GitHub assets)? Exact packages, versions, URLs, license, torch, limits, NaN handling

### Takeaway
**TabPFN v1 is the only tabular foundation model whose weights I verified as obtainable from PyPI.** The checkpoint is not in any 0.1.x wheel. It sits inside the yanked `tabpfn==0.1` sdist on files.pythonhosted.org, and `tabpfn==0.1.11` also auto-downloads it from a GitHub tag.

The other models:
- **HyperFast:** weights on figshare, not HF. Usable only if figshare is reachable, and the license is CC BY-NC.
- **CARTE:** the pretrained GNN is bundled in its 40 MB wheel, but it needs a fastText model and targets string-valued tables, so it is a poor fit here.
- **HuggingFace-only:**
  - TabPFN v2, 2.5, 2.6, v3 and v3.5 (gated by license acceptance from v2.5 on).
  - TabICL (v1 and v2).
  - TabDPT.
  - Mitra and TabPFNMix (AutoGluon).
  - LimiX (README lists HF plus a ModelScope organisation page; ModelScope reachability is unverified).

### Cited Findings

**Summary table** (rows verified in this session unless marked otherwise):

| Model | Package / version (upload date) | Where the weights come from | Non-HF path? | License | torch | Size limits | NaN |
|---|---|---|---|---|---|---|---|
| TabPFN v1 | `tabpfn==0.1.11` (wheel 0.15 MB, 2025-01-09; the only non-yanked 0.1.x) | (a) auto-download from `https://github.com/PriorLabs/TabPFN/raw/refs/tags/v1.0.0/tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt`; (b) inside the yanked sdist `tabpfn==0.1` (95.92 MB) | **YES**: (b) verified; (a) in code, but my proxy returned 403 | README text says Apache-2.0; the METADATA classifier says MIT (inconsistent; both permissive) | `torch>=1.9.0` | ≤100 features (hard `ValueError`), ≤1024 training rows (error unless `overwrite_warning=True`), ≤10 classes | Accepted; see Q2 |
| TabPFN v2 / 2.5 / 2.6 / v3 / v3.5 | `tabpfn` 2.0.0 → 10.3.0 (10.3.0 wheel 0.94 MB, 2026-11-26) | `hf_hub_download`, falling back to `https://huggingface.co/{repo_id}/resolve/main/{filename}` (e.g. `Prior-Labs/TabPFN-v2-clf`); one-time license acceptance required | NO | package Apache-2.0; weights under Prior Labs license terms | `torch>=2.5` | not checked | native |
| TabICL (v1 and v2) | `tabicl==2.2.0` (2026-09-02) | HF `jingang/TabICL`; default checkpoint `tabicl-classifier-v2-20260212.ckpt` | NO | BSD-3-Clause (Soda team, Inria) | `torch>=2.2` | not checked | not checked |
| TabDPT | `tabdpt==1.3.2` (2026-11-02) | HF `Layer6/TabDPT`, file `tabdpt1_3.safetensors` | NO | Apache-2.0 | `torch>=2.6,<3`, `faiss-cpu` | not checked | `missing_indicators` option |
| Mitra, TabPFNMix | `autogluon.tabular==1.6.3` (2026-09-18) | HF `autogluon/mitra-classifier`, `autogluon/tabpfn-mix-1.0-classifier` | NO | package Apache-2.0 | yes | — | — |
| LimiX (16M, 2M, LimiX-2 400M) | not on PyPI (PyPI `limix` 3.0.4 is an unrelated 2019 package) | HF `stable-ai/LimiX-1_16M`, `LimiX-1_2M`, `LimiX-2`; ModelScope organisation page | ModelScope unverified | Stable AI license (Apache-derived); LimiX-2 weights non-commercial | `torch>=2.9.1`, Python ≥3.12 | not stated | imputation task (LimiX-2) |
| HyperFast | `hyperfast==1.1.1` (2026-10-20) | figshare `https://figshare.com/ndownloader/files/43484094` (`hyperfast.ckpt`) | YES if figshare is reachable (blocked in my sandbox) | CC BY-NC 4.0 | `torch>=1.10.2`, `scikit-learn<1.7` | — | mean / most-frequent imputation |
| CARTE | `carte-ai==0.0.26` (wheel 40.33 MB, 2025-01-24) | GNN bundled in the wheel (`carte_ai/data/etc/kg_pretrained.pt`, 40,212,939 B); needs a fastText model | partial | MIT | torch + torch-geometric + fasttext | — | — |
| TP-BERTa | not checked | **unverified** | unverified | — | — | — | — |

**Sources for the table:**
- **TabPFN v1:**
  - Versions, sizes, yanked status and the 0.1 sdist: [PyPI tabpfn JSON](https://pypi.org/pypi/tabpfn/json).
  - Download URL, limits and interface: [tabpfn 0.1.11 wheel, `scripts/transformer_prediction_interface.py`](https://pypi.org/project/tabpfn/0.1.11/#files).
- **TabPFN 2.x / 10.x:**
  - [PyPI tabpfn JSON](https://pypi.org/pypi/tabpfn/json).
  - `tabpfn/model_loading.py` and `tabpfn/errors.py` in the [10.3.0 wheel](https://pypi.org/project/tabpfn/10.3.0/#files). Lines 66–70 define the versions "v2.5", "v2.6", "v3", "v3.5" and "v3.5-fast". `errors.py` says "TabPFN requires a one-time license acceptance to download model weights … TabPFN works offline once the weights are downloaded."
  - The 2.0.9 wheel points to the weights license at `http://priorlabs.ai/tabpfn-license` and documents the `TABPFN_MODEL_CACHE_DIR` environment variable.
- **TabICL:** `tabicl/_sklearn/classifier.py` line 349 (`repo_id = "jingang/TabICL"`) and `_finetune/classifier.py` ([PyPI tabicl 2.2.0](https://pypi.org/project/tabicl/2.2.0/#files)).
- **TabDPT:** `tabdpt/estimator.py` (`_HF_REPO_ID = "Layer6/TabDPT"`). PyPI lists the paper as arXiv 2410.18164 ([PyPI tabdpt](https://pypi.org/project/tabdpt/1.3.2/)).
- **AutoGluon:** grep of the wheel found the repo ids `autogluon/mitra-classifier`, `autogluon/mitra-regressor`, `autogluon/tabpfn-mix-1.0-classifier` and `Layer6/TabDPT` ([PyPI autogluon.tabular 1.6.3](https://pypi.org/project/autogluon.tabular/1.6.3/)).
- **LimiX:** [LimiX README](https://raw.githubusercontent.com/limix-ldm-ai/LimiX/main/README.md), which gives the HF repos, ModelScope organisation link, licenses, `torch>=2.9.1`, Python ≥3.12, and that `--device cpu` is accepted but CPU performance is undocumented. Search results also show HF repos under `stableai-org/LimiX-16M` and `stableai-org/LimiX-2M` ([search hit](https://huggingface.co/stableai-org/LimiX-2M)), so the namespace differs between README and HF. Paper: [arXiv 2509.03505](https://arxiv.org/abs/2509.03505).
- **HyperFast:** `hyperfast/config.py` (`"model_url": "https://figshare.com/ndownloader/files/43484094"`, `"model_path": "hyperfast.ckpt"`) and `hyperfast.py` (`SimpleImputer(strategy="mean")` for numeric and `"most_frequent"` for categorical; `allow_nan` tag) ([PyPI hyperfast 1.1.1](https://pypi.org/project/hyperfast/1.1.1/)). My proxy answered figshare with "403 Forbidden (agent proxy: no rule or network setting allows this host)" (own sandbox run).
- **CARTE:** wheel listing and `carte_table_to_graph.py` (`lm_model: str = "fasttext"`; `fasttext_model_path` is required for fasttext). Requirements include torch-geometric, fasttext and tabpfn ([PyPI carte-ai 0.0.26](https://pypi.org/project/carte-ai/0.0.26/)).
- **Mitra:** NeurIPS 2025 paper, "Mitra: Mixed Synthetic Priors for Enhancing Tabular Foundation Models" ([NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/177d68f4adef163b7b123b5c5adb3c60-Abstract-Conference.html); [arXiv 2510.21204](https://arxiv.org/pdf/2510.21204)).
- **LimiX-2M:** paper arXiv 2606.04485, described as accepted at ICML 2026 per the [LimiX README](https://raw.githubusercontent.com/limix-ldm-ai/LimiX/main/README.md).

**torch from PyPI:**
- PyPI hosts only CUDA-enabled Linux x86_64 torch wheels:
  - `torch-2.5.1-cp313-cp313-manylinux1_x86_64.whl` is 906 MB plus 13 nvidia/triton dependencies (≈2.09 GB).
  - torch 2.6.0 is 767 MB plus ≈2.28 GB.
  - The latest, torch 2.15.0, is 539 MB plus CUDA-13 nvidia dependencies.
  - Source: [PyPI torch JSON](https://pypi.org/pypi/torch/json).
- These wheels **run on a CPU-only machine**: `torch 2.5.1+cu124` worked end to end. The whole venv was 4.8 GB, and the full dependency install took about 40 s on my link (own sandbox run).
- `pip install --no-deps torch` **does not work**: `import torch` fails with "ValueError: libcublas.so.*[0-9] not found in the system path" (own sandbox run). The ~2 GB of nvidia-* wheels are therefore mandatory.

**Packages not on PyPI:** `mothernet`, `nanotabpfn` and `tabpfn-v1` return 404 on PyPI (own query of `https://pypi.org/pypi/<pkg>/json`).

**Retrieval / MLP families (no pretrained weights needed):**
- `pytabkit==1.8.0` (Apache-2.0) ships `TabR_S_D_Classifier`, `TabR_HPO_Classifier`, `TabM_D_Classifier` and `RealMLP_TD_Classifier`. It requires `torch>=2.0` and `pytorch-lightning>=2.0` ([PyPI pytabkit](https://pypi.org/project/pytabkit/1.8.0/)).
- `tabm==0.0.3` is also on PyPI ([PyPI tabm](https://pypi.org/project/tabm/0.0.3/)).

### Inferences
- **Offline-feasible TFMs, best to worst:**
  1. TabPFN v1: verified.
  2. HyperFast: only if `curl -sIL https://figshare.com/ndownloader/files/43484094` succeeds in the user's sandbox.
  3. CARTE: weights are present, but it needs fastText `cc.en.300.bin` from a non-PyPI host, and its inductive bias (string entities) does not suit 37 numeric + 12 low-cardinality categorical columns.
- **Everything newer (2025–2026) is HF-gated**, including TabPFN-2.5/2.6/v3/v3.5, TabICLv2, TabDPT 1.3, Mitra and LimiX. The only route would be manual weight transfer: download elsewhere, then fetch from a GitHub release asset. That depends on each license and on course rules. Do not re-host the gated TabPFN ≥2.5 weights.
- **A local LLM in the sandbox is impossible for the same reason:** GGUF and HF weights are blocked. So "LLM-in-the-loop" must mean the analyst LLM writing artifacts (code, priors, rules), not a model called at runtime.

### Gaps
- The GitHub URL that TabPFN 0.1.11 auto-downloads from (tag v1.0.0) could not be fetched from my sandbox (403 from my proxy). It is unverified that the file still exists at that tag. The PyPI path is verified and is the recommended one.
- figshare (HyperFast) and ModelScope (LimiX) reachability from the user's sandbox is unknown.
- TP-BERTa and MotherNet weight hosting was not verified in this session. Treat both as unavailable.
- The weight licenses on the HF model cards for TabICL, TabDPT and Mitra were not fetched; only package-level licenses were checked.

---

## Q2. Is the TabPFN v1 checkpoint bundled inside its PyPI wheel? What does a minimal offline run look like?

### Takeaway
**No: no 0.1.x wheel contains the checkpoint.** All 0.1.x wheels are 0.08–0.16 MB, and `tabpfn==0.1.11` downloads the 103 MB checkpoint on first use from a GitHub tag.

**But the yanked first release's sdist, `tabpfn-0.1.tar.gz` (95.92 MB), contains the exact checkpoint.** I verified that it:
- loads on the current PyTorch, even with `weights_only=True`;
- runs fully offline on CPU in 7–19 s per fit-and-predict at the project's size (222 training rows → 668 test rows);
- needs a one-line patch only for scikit-learn ≥1.8.

### Cited Findings
- **Release files on PyPI** ([PyPI tabpfn JSON](https://pypi.org/pypi/tabpfn/json)):
  - `tabpfn 0.1.11`: wheel 153,154 B and sdist 0.59 MB, uploaded 2025-01-09, **not yanked**.
  - Versions 0.1 to 0.1.10 are all yanked.
  - The `0.1` sdist is 95.92 MB (2022-10-11, yanked).
  - The 0.1.1, 0.1.2, 0.1.3 and 0.1.7 sdists are 5.15–5.16 MB, too small to hold the checkpoint.
- **The 0.1.11 wheel holds only code**, notebooks and tests. Its listing includes `tabpfn/PriorFittingCustomPrior.ipynb`, `tabpfn/train.py` and `tabpfn/priors/*.py`. `check_file()` prints "We have to download the TabPFN … It has about 100MB" and fetches the GitHub tag URL with `requests.get` ([tabpfn 0.1.11 wheel](https://pypi.org/project/tabpfn/0.1.11/#files)).
- **The yanked sdist contains the checkpoint.** `tar tzvf` of `https://files.pythonhosted.org/packages/2e/fb/cdbd8996cf3aab162a9f03a2989a4896ba9aae59e9d0e3409f788609ccc3/tabpfn-0.1.tar.gz` shows `tabpfn-0.1/tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt` at **103,350,223 bytes**, sha256 `3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392` (own sandbox run; URL from [PyPI tabpfn 0.1 JSON](https://pypi.org/pypi/tabpfn/0.1/json)).
- **Checkpoint contents** (own sandbox run, torch 2.5.1):
  - `torch.load(..., weights_only=True)` succeeds, so torch ≥2.6, where `weights_only=True` is the default, should also load it.
  - 25,821,716 parameters.
  - Config: `emsize=512`, `nlayers=12`, `nhead=4`, `num_features=100`, `max_num_classes=10`, `bptt=1024`.
  - `nan_prob_no_reason = nan_prob_a_reason = nan_prob_unknown_reason = 0.0`: the prior was trained without NaNs.
- **Interface signature:** `TabPFNClassifier(device='cpu', base_path=<package dir>, model_string='', N_ensemble_configurations=3, no_preprocess_mode=False, multiclass_decoder='permutation', feature_shift_decoder=True, only_inference=True, seed=0, no_grad=True, batch_size_inference=32, subsample_features=False)` (own sandbox run).
- **Limits** (code plus own sandbox run):
  - 118 features raises `ValueError('The number of features for this classifier is restricted to ', 100)`.
  - `subsample_features=True` with 118 columns works by randomly subsampling to 100.
  - More than 1024 training rows raises unless `overwrite_warning=True`.
  - More than 10 classes raises.
- **NaN handling:**
  - `fit` and `predict` call sklearn checks with NaN allowed.
  - Standardisation uses NaN-aware train mean and std (`torch_nanmean` and `torch_nanstd` in `utils.py`), and outlier removal is NaN-aware.
  - The encoder code contains `torch.nan_to_num(x, nan=0.0)` (`encoders.py` lines 185 and 198). In effect this is mean imputation with **no missingness indicator** (source reading of the [0.1.11 wheel](https://pypi.org/project/tabpfn/0.1.11/#files)).
  - With 30% MCAR NaNs the outputs contained no NaN (own sandbox run).
- **scikit-learn ≥1.8 incompatibility:** on scikit-learn 1.9.1, `fit` raises `TypeError: check_X_y() got an unexpected keyword argument 'force_all_finite'`. Replacing it with `ensure_all_finite=False` in `scripts/transformer_prediction_interface.py` fixes it (own sandbox run).
- **Timings** on 2 CPU threads, synthetic 222 train × 60 features, predicting 668 rows (own sandbox run):

  | Data | `N_ensemble_configurations` | Time | AUROC |
  |---|---|---|---|
  | complete | 4 | 7.1 s | 0.884 |
  | complete | 32 | 18.8 s | 0.885 |
  | 30% NaN | 4 | 5.4 s | 0.807 |
  | 30% NaN | 32 | 17.5 s | 0.808 |

- **License:** the 0.1.11 METADATA classifier says "MIT License" while its README says "Licensed under the Apache License, Version 2.0". The LICENSE reads "Copyright 2022 The University of Freiburg (Noah Hollmann, Samuel Müller, Katharina Eggensperger, Frank Hutter)" ([tabpfn 0.1.11 wheel](https://pypi.org/project/tabpfn/0.1.11/#files)).

**Minimal offline recipe (verified end to end except step 0b):**
```bash
# 0a. torch from PyPI (CUDA build; runs on CPU). Do NOT use --index-url download.pytorch.org (blocked).
pip install "torch==2.5.1" "tabpfn==0.1.11"          # ~3 GB incl. nvidia-* deps (mandatory)
# 0b. (alternative, unverified here) first TabPFNClassifier() call auto-downloads from the GitHub tag v1.0.0
# 1. checkpoint from PyPI's yanked first sdist (files.pythonhosted.org is the same host pip uses)
mkdir -p /tmp/tpfn && cd /tmp/tpfn
curl -L -o tabpfn-0.1.tar.gz https://files.pythonhosted.org/packages/2e/fb/cdbd8996cf3aab162a9f03a2989a4896ba9aae59e9d0e3409f788609ccc3/tabpfn-0.1.tar.gz
tar -xzf tabpfn-0.1.tar.gz tabpfn-0.1/tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt
echo "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392  tabpfn-0.1/tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt" | sha256sum -c
SP=$(python -c "import tabpfn,os;print(os.path.dirname(tabpfn.__file__))")
mkdir -p "$SP/models_diff" && cp tabpfn-0.1/tabpfn/models_diff/*.cpkt "$SP/models_diff/"
# 2. only if scikit-learn >= 1.8:
sed -i 's/force_all_finite=False/ensure_all_finite=False/g' "$SP/scripts/transformer_prediction_interface.py"
```
```python
import numpy as np
from tabpfn import TabPFNClassifier
clf = TabPFNClassifier(device="cpu", N_ensemble_configurations=32, seed=0)  # paper-style 32 members
clf.fit(X_train, y_train)                 # float array, <=100 cols, NaN allowed, <=1024 rows
p = clf.predict_proba(X_eval)[:, 1]       # no network access needed once the .cpkt is in models_diff/
```

### Inferences
- **Treat NaN explicitly.** The v1 network never saw missing values in pretraining (`nan_prob_* = 0`), and its NaN path is zero-fill after standardisation. Feed it the existing knowledge-first or EM / feature-propagation imputed matrix plus explicit missingness indicators, rather than raw NaNs. On synthetic MCAR, 30% NaN lowered AUROC from 0.884 to 0.807, though that drop mostly reflects lost information.
- **Fit the 100-feature cap deliberately** instead of using random `subsample_features`. The 118 one-hot columns need about 20 removed. Candidates for removal: the 14 WISC subtests (about 5% observed) collapsed into 1–2 knowledge-derived composites, and IQ-test-type one-hots that are pure site proxies. Let validation choose between "with" and "without" SITE one-hots.
- **Budget runtime:** about 20 s per fit-and-predict at N=32 on 2 threads. 20 seeds × 3–6 variants comes to roughly 20–40 min on 2 threads, less with more cores.

### Gaps
- Whether the GitHub tag asset is still live is unverified (blocked in my sandbox).
- Unpatched behaviour on scikit-learn 1.6–1.7, where `force_all_finite` is deprecated but present, was not tested. The `sed` patch works on ≥1.6.
- The exact Python version of the user's sandbox is unknown. torch 2.5.1 has cp39–cp313 wheels; for a newer Python, use a newer PyPI torch, since the `weights_only=True` load succeeded.

---

## Q3. LLM-guided feature engineering (CAAFE, FeatLLM, OCTree, LLM-FE): how to emulate it faithfully when the analyst *is* the LLM, and a leakage-safe protocol

### Takeaway
All four methods share a two-step structure that the analyst can reproduce without an API:
1. An LLM proposes features or rules as code from a textual description of the task and columns.
2. A data-driven loop evaluates each proposal and accepts or rejects it.

Faithful emulation means:
- The analyst writes the proposals as a frozen code artifact.
- An automated, per-seed acceptance rule decides on that seed's validation split only.
- Any iterative feedback (CAAFE/OCTree/LLM-FE style) is restricted to train-only signals from one development seed and is logged.
- Labeled rows must never enter the analyst's context, because the conversation persists across seeds and seed-s training rows are other seeds' test rows.

### Cited Findings
- **CAAFE** ([NeurIPS 2023 poster](https://neurips.cc/virtual/2023/poster/72592); [arXiv 2305.03403](https://arxiv.org/abs/2305.03403v5)): Hollmann, Müller, Hutter, "Large Language Models for Automated Data Science: Introducing CAAFE for Context-Aware Automated Feature Engineering", NeurIPS 2023.
  - PyPI `caafe==0.1.6` (2023-06-17) requires `openai`, `kaggle`, `openml==0.12.0` and `tabpfn`. Its license classifier is "Free for non-commercial use" ([PyPI caafe](https://pypi.org/project/caafe/0.1.6/)). It cannot run here as-is because it calls OpenAI.
- **FeatLLM** ([PMLR v235](https://proceedings.mlr.press/v235/han24f.html); [arXiv 2404.09491](https://arxiv.org/html/2404.09491v2)): Han, Yoon, Arik, Pfister, "Large Language Models Can Automatically Engineer Features for Few-Shot Tabular Learning", ICML 2024.
- **OCTree** ([NeurIPS 2024 poster](https://neurips.cc/virtual/2024/poster/96262); [arXiv 2406.08527](https://arxiv.org/abs/2406.08527v2)): "Optimized Feature Generation for Tabular Data via LLMs with Decision Tree Reasoning", NeurIPS 2024.
- **LLM-FE** ([ICLR 2026 virtual page](https://iclr.cc/virtual/2026/10018706); [arXiv 2503.14434](https://arxiv.org/abs/2503.14434)): "LLM-FE: Automated Feature Engineering for Tabular Data with LLMs as Evolutionary Optimizers", listed at ICLR 2026.
- **Method details recalled from memory, not re-fetched this session** (verify before citing specifics):
  - CAAFE iteratively asks the LLM for pandas code that adds features, using the dataset description, column names and sample values. It keeps a code block only if cross-validated ROC AUC and accuracy improve, and feeds the result back. Its abstract reports a mean ROC AUC rise from 0.798 to 0.822 across 14 datasets (improving 11 of 14). **[numbers unverified this session]**
  - FeatLLM prompts with a task description and few-shot labeled examples to obtain class-wise rules. It parses them into binary features, fits a simple linear model, and bags over several rule sets; inference needs no LLM. **[unverified]**
  - OCTree feeds back a decision tree, serialised as text, plus validation scores to steer the LLM's next rule. **[unverified]**
  - LLM-FE runs an evolutionary, FunSearch-like search over feature-transformation programs, with validation score as fitness and a buffer of top programs in the prompt. **[unverified]**

### Inferences

**Leakage-safe protocol for an analyst-LLM (applies to Q3, Q4 and candidates 2–7):**
1. **Pre-registration.** Before computing anything label-dependent, the analyst writes `knowledge_card.yaml` and `features_kb.py`. Each entry carries a rationale and a literature source (non-ABIDE where possible). Hash and timestamp the files.
   - Allowed inputs: the data dictionary, label-free marginals (ranges, missingness rates per site; computing these on all 1112 rows is consistent with the existing label-free transductive graph), and general literature.
   - Forbidden: DX_GROUP-stratified statistics, ABIDE papers' group tables (they aggregate test labels), and any test-set result, including the "persistent error" analysis if it came from test predictions.
2. **No labeled rows in the analyst's context.** The analyst's memory persists across the 20 seeds, and a row seen with its label as seed-s training data is test data in other seeds. This rules out a FeatLLM- or CLLM-faithful "few-shot examples in the prompt" step unless it is redone in a fresh context per seed, which is infeasible.
3. **Automated per-seed acceptance.** A script, not the analyst, accepts features or prior strength using only that seed's validation split. The rule: greedy forward selection over the K pre-registered candidates, acceptance threshold δ (e.g. ΔAUROC ≥ 0.005), cap of 5 features, and the "no knowledge" option always included (η=0 or s=0 fallback). The final model is retrained on train only.
4. **Optional faithful feedback loop (Level B).**
   - Use one development seed (e.g. seed 0).
   - The analyst may see only train-internal signals: repeated inner cross-validation on the 222 training rows, a depth-3 tree fitted on train serialised as text (OCTree-style), and the accept/reject log.
   - Run at most 3 rounds of at most 10 proposals, then freeze.
   - Report Level B separately as exploratory. Even train-only feedback from seed 0 touches rows that are test rows in other seeds, a small but real contamination.
5. **Reporting.** Report 20-seed paired differences versus the current best. Run a placebo arm with random features matched in count and type. Log every proposal, including rejections, to expose the multiple-comparison budget.

**Faithfulness mapping:**

| Method | What the analyst does | What the code does |
|---|---|---|
| CAAFE | writes code blocks | automated CV- or validation-gated accept/reject |
| OCTree | reads train-tree text and proposes new rules | same gating |
| LLM-FE | maintains a population of programs, mutates the top-k each generation | validation fitness (per seed) |
| FeatLLM | writes rules from knowledge only (zero-shot) | fits rule weights on train |

### Gaps
- The precise CAAFE, FeatLLM, OCTree and LLM-FE prompt formats and scoring were not re-read this session. The emulation above preserves the propose-then-validate structure, not exact prompts.
- No published evidence was found on how much validation overfitting arises when an LLM proposes features over several feedback rounds on n≈222. Hence the caps.

---

## Q4. LLM-elicited priors beyond monotonicity (AutoElicit, LLM-Lasso, informative Bayesian logistic-regression priors and GP means, LLM-generated synthetic data such as CLLM): which are novel and sensible here, and how to ablate them

### Takeaway
**Most sensible and novel here:**
- (i) An AutoElicit / Gouk–Gao-style informative Gaussian prior (or mixture of priors) on a Bayesian logistic regression over a dozen construct features.
- (ii) An LLM-elicited **parametric mean function** for the existing additive GP classifier. I found no precedent for this, so it is the most novel option.

LLM-Lasso is sensible but overlaps with the already-tested "Knowledge ARD". CLLM-style synthetic data is the least plausible, since knowledge-generated rows can only re-encode a prior, at most equivalent to a data-based prior.

**Ablate every variant with four matched arms on 20 paired seeds**, plus a strength sweep chosen on validation:
- literature/analyst prior;
- random prior (sign- or feature-permuted, same magnitudes);
- train-estimated empirical-Bayes prior, using split-train to avoid double dipping;
- flat/no prior.

### Cited Findings
- **AutoElicit** — Capstick, Krishnan, Barnaghi, "AutoElicit: Using Large Language Models for Expert Prior Elicitation in Predictive Modelling", *Proceedings of ICML 2025*, PMLR 267:6746–6777 ([PMLR](https://proceedings.mlr.press/v267/capstick25a.html); [arXiv 2411.17284](https://arxiv.org/abs/2411.17284v5)).
  - It elicits priors for "specialised and interpretable linear models".
  - Reported results: priors are informative and refinable in natural language, reduce error versus uninformative priors with fewer labels, and consistently outperform in-context learning.
  - It reports more than six months of labelling effort saved in a urinary-tract-infection task using sensor data from people living with dementia.
  - Code: [github.com/alexcapstick/llm-elicited-priors](https://github.com/alexcapstick/llm-elicited-priors).
- **Gouk & Gao**, "Automated prior elicitation from large language models for Bayesian logistic regression", AutoML Conference 2024, Paris, 9–12 Sept 2024 ([Edinburgh Research Explorer](https://www.research.ed.ac.uk/en/publications/automated-prior-elicitation-from-large-language-models-for-bayesi/)).
  - Method: the LLM *generates synthetic data* and the label distribution it associates with those data is modelled to build the prior.
  - It reports "an absolute improvement of more than 10% accuracy in the severely data-scarce regime".
- **LLM-Lasso** — Zhang, Sagan, Goto, Mutter, Phillips, Alizadeh, Lee, Blanchet, Pilanci, Tibshirani, "LLM-Lasso: A Robust Framework for Domain-Informed Feature Selection and Regularization", arXiv 2502.10648 v3 (12 Aug 2025), no peer-reviewed venue stated ([arXiv HTML v3](https://arxiv.org/html/2502.10648v3)).
  - Penalised objective: λ·Σ w_j|β_j|, with w_j = v_j^η, where v_j is the inverse of the LLM's importance score for feature j and η ∈ {0,…,η_max}.
  - η is selected by k-fold cross-validation. η=0 recovers the plain Lasso, so the CV loss is never worse than Lasso.
  - Robust to adversarial base64-renamed genes, whereas the "LLM-Score" baseline fell below random.
  - Small-scale datasets include Diabetes and Glioma.
- **"LLM Sparsity Prior for Robust Feature Selection"**, arXiv 2605.23102 (2026). Only the title was verified, from a search hit ([arXiv](https://arxiv.org/abs/2605.23102)).
- **"Using Large Language Models to Suggest Informative Prior Distributions in Bayesian Statistics"**, arXiv 2506.21964 ([arXiv HTML](https://arxiv.org/html/2506.21964v1)). A journal version, "Using large language models to suggest informative prior distributions in Bayesian regression analysis", is on PMC ([PMC12480929](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12480929/)). Only titles were verified; the PMC page was behind a browser check.
- **CLLM** — Seedat, Huynh, van Breugel, van der Schaar, "Curated LLM: Synergy of LLMs and Data Curation for tabular augmentation in low-data regimes", ICML 2024 ([PMLR v235](https://proceedings.mlr.press/v235/seedat24a.html); [arXiv 2312.12112](https://arxiv.org/html/2312.12112v3)). From memory, unverified this session: an LLM generates samples conditioned on a few real examples and context, and curation keeps synthetic samples with high confidence and low aleatoric uncertainty under the training dynamics of a model fitted on real data.

### Inferences
**Novelty and sense here (ranked):**
1. **LLM-elicited GP mean function.** No precedent found. It fits the user's strongest component and targets data-sparse regions.
2. **Mixture-of-elicitations Bayesian logistic regression.** AutoElicit-like, but new for ASD phenotype/QC data, and it gives a clean, interpretable knowledge-vs-data experiment.
3. **LLM-Lasso.** A sensible, cheap third model and a principled feature selector for TabPFN's 100-column cap, but conceptually close to Knowledge ARD (+0.29%p).
4. **CLLM-style synthetic rows.** Implausible at n=222, and faithful CLLM conflicts with Q3 rule 2.

**Other "beyond-monotonicity" knowledge types worth eliciting:**
- interaction priors (sex×IQ, age×motion, VIQ–PIQ discrepancy);
- missingness-mechanism priors (structural, site-protocol, versus informative);
- subgroup or mixture priors (a high-IQ Asperger-like ASD subtype, which is DSM-IV-era knowledge);
- site random-effect variance;
- kernel-structure priors (which construct pairs get interaction kernels).

**Ablation template** (all on the same 20 seeds, paired):

| Arm | Content |
|---|---|
| L | analyst/literature prior |
| R | random: same magnitudes, random signs and/or permuted feature assignment, 10 draws per seed (a placebo distribution) |
| T | train-estimated: empirical Bayes on train only; fit on a bootstrap half of train and condition on the other half, to avoid double use |
| N | flat / weakly-informative N(0,1) |

- Prior strength τ ∈ {0.5, 1, 2} is chosen on validation, with τ→∞ meaning the arm is switched off.
- Report:
  - Δ(L−N), Δ(L−R) and Δ(L−T) for AUROC and accuracy, as mean ± SD with a paired test across seeds.
  - The percentile of L within the R placebo distribution.
- Seeds share subjects, so use a variance-corrected resampled t-test (Nadeau & Bengio 2003; from memory, not re-verified) or report bootstrap intervals.
- Interpretation:
  - L > R with L ≈ T: correct but redundant knowledge.
  - L > T: knowledge adds information beyond 222 samples.
  - L < N: harmful or overconfident prior.

### Gaps
- AutoElicit's exact aggregation (e.g. a mixture over many task descriptions) and its prior family were not visible on the abstract page and need the PDF.
- The findings of the 2025 PMC study on LLM-prior calibration (overconfidence, sign accuracy) could not be read.
- No paper was found that uses LLM-elicited mean functions for GP classification. Absence of evidence after limited search, not proof of novelty.

---

## Q5. Can a small prior-fitted network be trained on CPU on a domain-informed synthetic prior? Is there precedent? Is retrieval (TabR) worthwhile?

### Takeaway
**Precedent exists, and the code path is offline-feasible:**
- nanoTabPFN trains a small TabPFN-v2-style model in about 1 minute on one GPU, in under 500 lines.
- A 2026 speedrun reaches its target in 0.92 GPU-minutes.
- TabPFN v1's and TabICL's PyPI wheels ship prior and training code.

**On a 2-thread CPU, a tiny PFN costs about 1 s per training step** (batch 16 × 300 rows). A nanoTabPFN-sized run of 2,500 steps is therefore about 40 min, and 10k steps about 3 h. Feasible as an overnight experiment, not "minutes", unless the model, rows and batch are cut further or more cores are available.

**Expected accuracy gain is low.** A PFN only amortises Bayesian prediction under the prior you write. If that prior is simple, direct Bayesian inference (candidates 2–3) gives the same answer more cheaply.

**TabR is unlikely to help** given that ModernNCA was neutral.

### Cited Findings
- **nanoTabPFN** — Pfefferle, Hog, Purucker, Hutter, "nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN", arXiv 2511.03634, 2025-11-05 ([arXiv](https://arxiv.org/abs/2511.03634v1)).
  - Claims: "within one minute of pre-training on a single GPU (160,000x faster than TabPFN v2 pretraining)"; in a small-data setting it reaches "performance comparable to traditional machine learning baselines". CPU use is not mentioned.
  - The README ([github.com/automl/nanoTabPFN](https://github.com/automl/nanoTabPFN)) says "Train your own small TabPFN in less than 500 LOC and a few minutes" (Apache-2.0).
  - Its prior is a downloaded dump, `300k_150x5_2.h5`, from figshare.
  - The example model has embedding 96, 4 heads, MLP 192 and 3 layers, trained for 2,500 steps at batch 32. Dependencies: numpy, torch, schedulefree, h5py, scikit-learn.
- **Speedrun** — Öztürk, Pfefferle, Hutter, "Speedrunning Tabular Foundation Model Pretraining", arXiv 2606.03681 (2 June 2026; prepared for the 2nd ICML Workshop on Foundation Models for Structured Data) ([arXiv PDF](https://arxiv.org/pdf/2606.03681)).
  - Hardware: one NVIDIA L40S GPU.
  - The baseline reaches the target in 74.32 min using 80,576 synthetic datasets; the best record takes 0.92 min with 3,648 datasets.
  - Prior: a TabICL prior dump with ≤1000 rows, ≤20 features and ≤8 classes.
  - The long run reaches about 0.82 mean AUROC versus 0.8286 for TabPFN v2.5 without preprocessing or ensembling, on subsampled TabArena.
  - CPU training is not discussed. Code: [github.com/borawhocodess/modded-nanotabpfn](https://github.com/borawhocodess/modded-nanotabpfn).
- **Prior and training code on PyPI:**
  - The TabPFN v1 0.1.11 wheel contains `train.py`, `priors/{mlp,fast_gp,flexible_categorical,differentiable_prior,prior_bag}.py` and `PriorFittingCustomPrior.ipynb` ([PyPI tabpfn 0.1.11](https://pypi.org/project/tabpfn/0.1.11/#files)).
  - The `tabicl==2.2.0` wheel contains `tabicl/prior/{_mlp_scm,_tree_scm,_graph_scm,_reg2cls,_hp_sampling,...}.py` ([PyPI tabicl](https://pypi.org/project/tabicl/2.2.0/#files)).
  - Both verified by file listing.
- **CPU benchmark** (own sandbox run; PyTorch 2.5.1, 2 threads, PFN-style encoder in which every row attends only to training rows, AdamW):

  | Width d | Layers L | Batch B | Rows N | Params | Time per step | 10k steps |
  |---|---|---|---|---|---|---|
  | 64 | 3 | 16 | 300 | 0.15M | 1.02 s | ≈170 min |
  | 128 | 4 | 16 | 300 | 0.80M | 2.68 s | — |
  | 128 | 6 | 32 | 450 | 1.20M | 5.51 s | — |

- **TabR is available offline** as `pytabkit` `TabR_S_D_Classifier` / `TabR_HPO_Classifier` (Apache-2.0, torch + lightning) ([PyPI pytabkit](https://pypi.org/project/pytabkit/1.8.0/)).
- **Domain-specific PFN precedents (from memory; IDs not re-verified this session):**
  - PFNs: Müller et al., "Transformers Can Do Bayesian Inference", ICLR 2022, arXiv 2112.10510.
  - LC-PFN: Adriaensen et al., "Efficient Bayesian Learning Curve Extrapolation using Prior-Data Fitted Networks", NeurIPS 2023, arXiv 2310.20447.
  - ForecastPFN: Dooley et al., NeurIPS 2023, arXiv 2311.01933.
  - TabR: Gorishniy et al., "TabR: Tabular Deep Learning Meets Nearest Neighbors", ICLR 2024, arXiv 2307.14338.

### Inferences
- **Make it cheap.**
  - Cap rows at 222 context + 222 query and features at about 24.
  - Use d=64, L=3.
  - Split attention into train↔train self-attention and query→train cross-attention, which cuts the N² cost by about 2×.
  - Use JAX `jit` with optax (already in the sandbox) or torch.
  - 2–5k steps then cost roughly 20–80 min on 2 threads, shorter with more cores.
- **Prior design: put the novelty in the structure, not the effect sizes.** Effect sizes would leak knowledge if taken from ABIDE papers. The structure should include:
  - 20 sites with random effects;
  - site-structured missing-not-at-random patterns (WISC only at a few sites, VIQ/PIQ missing when only FIQ was tested);
  - a latent class with heterogeneous subtypes (a high-IQ subtype);
  - motion → QC-metric and rater-fail coupling;
  - nuisance features;
  - broad, sign-agnostic effect-size hyperpriors.
- **TabR:** ModernNCA is essentially a simplified TabR and was neutral, and the kNN graph already exploits neighbourhoods label-free. Expect no gain. TabM (parameter-efficient MLP ensemble) is the only pytabkit model with some diversity value, and n=222 is small for MLPs.

### Gaps
- No CPU-trained tabular PFN result was found in the literature; all reported runs use GPUs.
- My benchmark used a naive masked full attention in PyTorch. JAX/XLA timings on the user's machine may differ by 2–5× either way (unmeasured).

---

## Q6 (Objective). Ranked list of feasible, novel candidates (8–15) with recipes

### Takeaway
I propose 11 candidates, ranked by novelty × plausibility × feasibility (each scored 1–5):

| Rank | Candidate | N | P | F | Score |
|---|---|---|---|---|---|
| 1 | TabPFN v1 offline, joint and construct-wise product of experts | 3 | 4 | 5 | 60 |
| 2 | AutoElicit-style mixture-prior Bayesian logistic regression with a 4-arm ablation | 4 | 3 | 5 | 60 |
| 3 | LLM-elicited GP prior mean (explicit basis functions) | 4 | 3 | 4 | 48 |
| 4 | Analyst-in-the-loop feature engineering (CAAFE/OCTree/LLM-FE emulation, incl. missingness semantics) | 3 | 3 | 5 | 45 |
| 5 | LLM-Lasso trust-tuned penalties, also as TabPFN's feature selector | 3 | 3 | 5 | 45 |
| 6 | CLLM / Gouk–Gao knowledge pseudo-data with curation | 4 | 2 | 4 | 32 |
| 7 | FeatLLM-style knowledge-rule features | 3 | 2 | 5 | 30 |
| 8 | Domain-prior PFN trained on CPU (JAX) | 5 | 2 | 3 | 30 |
| 9 | Manual weight transfer for HF-only TFMs (TabPFN v2, TabICL, TabDPT) | 2 | 4 | 2 | 16 |
| 10 | HyperFast via figshare | 2 | 2 | 3 | 12 |
| 11 | TabR / TabM via pytabkit | 1 | 2 | 4 | 8 |

### Cited Findings
- The key feasibility facts behind the ranking are cited in Q1–Q5 above:
  - TabPFN v1 offline path and timings (Q2);
  - HF-only status of the other TFMs (Q1);
  - AutoElicit, Gouk & Gao and LLM-Lasso designs (Q4);
  - nanoTabPFN and speedrun compute, and my CPU benchmark (Q5);
  - pytabkit TabR/TabM availability (Q1, Q5).
- The current best for context: 0.652 accuracy / 0.712 AUROC. Knowledge ARD gave +0.29%p and its placebo −0.11%p (user-provided project context).

### Inferences

**Cross-cutting caution (leakage).** If the "persistent errors are high-IQ/low-motion ASD and low-IQ/high-motion TC" and "IQ carries ~43% of the signal" analyses were computed on **test** predictions, any candidate *motivated* by them inherits test-informed design. Re-derive them on validation or train out-of-fold predictions before using them as justification, or state them as post-hoc. Never include label-derived phenotype columns (DSM-IV subtype, ADOS, ADI-R, SRS); the listed 49 columns already exclude them.

#### Candidate 1. Offline TabPFN v1, as joint and as "construct-wise product of experts"
1. **Name.** TabPFN v1 (PyPI-sdist checkpoint) in two forms: a joint model over ≤100 curated features, and an additive construct-wise expert ensemble.
2. **Citations.**
   - TabPFN v1: Hollmann, Müller, Eggensperger, Hutter, "TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second", ICLR 2023, arXiv 2207.01848. The author list matches the LICENSE in the wheel ([PyPI](https://pypi.org/project/tabpfn/0.1.11/)); the venue and ID are from memory.
   - PFNs: Müller et al., ICLR 2022 (from memory).
3. **Core idea.** Use the only runnable pretrained in-context learner as a third ensemble member. It conditions on the 222 training rows and does approximate Bayesian prediction under a broad synthetic prior. Extension: fit one TabPFN per knowledge construct (IQ, motion, image QC, demographics/site, rater QC) and add their logits. This mirrors the additive GP, but with a different inductive bias.
4. **Why it fits.** n=222 is TabPFN v1's sweet spot (≤1024 rows). The signal is weak and noisy, so Bayesian averaging helps. Construct blocks of ≤20 features avoid the 100-column cap and site-one-hot dilution.
5. **Recipe.**
   - Setup is exactly as in Q2.
   - Inputs:
     - knowledge-first / EM imputed numeric features;
     - missingness indicators for FIQ, VIQ, PIQ, HANDEDNESS and BMI;
     - a VIQ−PIQ feature;
     - a motion composite (mean z of `func_mean_fd`, `func_perc_fd`, `func_dvars`, `func_outlier`; z computed label-free);
     - QC-fail count;
     - optionally the SITE one-hots.
   - Keep the joint model at 100 features or fewer.
   - Code:
     ```python
     def tlogit(Xa, y, Xb, N=32, s=0):
         m = TabPFNClassifier(device="cpu", N_ensemble_configurations=N, seed=s).fit(Xa, y)
         p = m.predict_proba(Xb)[:, 1].clip(1e-6, 1 - 1e-6)
         return np.log(p / (1 - p))
     l0 = np.log(ytr.mean() / (1 - ytr.mean()))
     L_joint = tlogit(Xtr[:, J], ytr, Xev[:, J])
     L_poe = l0 + sum(w[k] * (tlogit(Xtr[:, B], ytr, Xev[:, B]) - l0) for k, B in blocks.items())  # w = 1 default
     ```
   - The final model averages logits with the current best: (L_xgb + L_gp + L_tabpfn)/3, or uses a validation-chosen weight in {0, 1/4, 1/3, 1/2}.
   - Label use:
     - Train labels: TabPFN context only.
     - Validation: choose joint vs PoE vs both, with or without site one-hots, the w (equal weights or non-negative stacking with ≤5 weights), and the ensemble weight.
     - Label-free: imputation, z-scores, composites.
     - Test: untouched.
6. **Expected effect and failure modes.** Speculative: standalone AUROC around XGBoost level; +0.3–1.0%p in the 3-way ensemble through diversity.
   - Failure modes:
     - site one-hots dominate;
     - zero-fill NaN semantics (pre-impute instead);
     - PoE over-counts correlated evidence (calibrate temperature on validation, since accuracy depends on threshold);
     - fine-tuning v1 (TuneTables-style) on 222 rows would overfit, so do not.
7. **Scores.** Novelty 3 (PoE-of-TabPFN by construct is unusual; plain TabPFN is not). Plausibility 4.
8. **Relation to the graph pipeline.** Sits on top. It can consume FP(X) (label-free graph imputation) and, for the motion and IQ composites, Â·FP(X).
9. **Availability.** Verified: `tabpfn==0.1.11` and `torch==2.5.1` from PyPI; checkpoint from the PyPI sdist (sha256 above); about 3 GB of disk.

#### Candidate 2. AutoElicit-style mixture-prior Bayesian logistic regression with literature / random / train-estimated ablation
1. **Name.** Elicited-prior BLR ("E-BLR").
2. **Citations.** AutoElicit, ICML 2025, PMLR 267 ([PMLR](https://proceedings.mlr.press/v267/capstick25a.html)). Gouk & Gao, AutoML 2024 ([Edinburgh](https://www.research.ed.ac.uk/en/publications/automated-prior-elicitation-from-large-language-models-for-bayesi/)).
3. **Core idea.** The analyst writes M≈6 independent "elicitations": prior mean and SD for standardised log-odds coefficients of about 12–20 construct features, each from a different framing (child psychiatrist, neuropsychologist, MRI methodologist…). Combine them as a Gaussian-mixture prior, run Laplace inference per component, and form the Bayesian-model-averaged predictive.
4. **Why it fits.** At n=222 informative priors matter. The construct features are interpretable (IQ level, VIQ−PIQ discrepancy, motion, sex, age, handedness, QC fails, missingness). It gives a clean scientific test of "does LLM knowledge help beyond data?", complementing the existing monotone-constraint ablation.
5. **Recipe.**
   - Features: z = train-standardised constructs (label-free).
   - Prior component m: β ~ N(μ_m, diag(τσ_m)²); intercept ~ N(0, 2²).
   - MAP: β̂_m = argmax Σ_i log σ(ỹ_i z_iᵀβ) − ½ Σ_j (β_j − μ_mj)² / (τσ_mj)², using `scipy.optimize.minimize` (L-BFGS).
   - Laplace: H_m = ZᵀWZ + diag(τσ_m)⁻²; log Z_m ≈ ℓ(β̂_m) − ½ (β̂_m−μ_m)ᵀ Σ_m⁻¹ (β̂_m−μ_m) − ½ log|Σ_m H_m|.
   - Model averaging: w_m ∝ Z_m.
   - Predictive: p(y=1|x) = Σ_m w_m σ(κ_m zᵀβ̂_m), with κ_m = (1 + π zᵀH_m⁻¹z / 8)^(−1/2).
   - About 80 lines of numpy/scipy.
   - Choose τ ∈ {0.5, 1, 2} on validation log-loss.
   - Ablation arms L / R / T / N as in Q4.
   - Label use:
     - Train: posterior.
     - Validation: τ, plus the ensemble weight if added to the best ensemble.
     - Knowledge card: label-free, pre-registered.
6. **Expected effect and failure modes.** Standalone probably below XGBoost/GP; ensemble gain 0–0.5%p (speculative). The main deliverable is the knowledge-vs-placebo effect estimate.
   - Failure modes: overconfident priors (σ too small); ABIDE-derived magnitudes sneaking into the card (leakage); site-confounded features.
7. **Scores.** Novelty 4, plausibility 3.
8. **Relation to the graph pipeline.** On top, as a 3rd or 4th member. It can take FP-imputed inputs.
9. **Availability.** numpy/scipy only (already installed). Optional `numpyro` from PyPI for HMC.

#### Candidate 3. LLM-elicited prior **mean function** for the additive GP classifier
1. **Name.** Knowledge-mean additive GP (KM-GP).
2. **Citations.**
   - No direct precedent found (see Q4 gaps).
   - Closest: AutoElicit ([PMLR](https://proceedings.mlr.press/v267/capstick25a.html)) and Gouk & Gao ([Edinburgh](https://www.research.ed.ac.uk/en/publications/automated-prior-elicitation-from-large-language-models-for-bayesi/)).
   - "Explicit basis functions" GP: Rasmussen & Williams, GPML 2006, §2.7 (from memory).
   - LLM Processes: Requeima et al., NeurIPS 2024, arXiv 2405.12856 (from memory).
3. **Core idea.** Replace the GP's zero mean with f(x) = h(x)ᵀβ + g(x), where β ~ N(b, B), b is the analyst's elicited coefficients (from candidate 2's card) and g is the existing additive construct GP. This is equivalent to mean H b and kernel K + H B Hᵀ. Knowledge shapes extrapolation where data are sparse (rare sites, missing IQ, extremes), while the GP still fits residual structure.
4. **Why it fits.** It extends the user's strongest component and changes behaviour mainly in data-poor regions. It is a genuinely different use of knowledge from ARD reweighting: a location prior instead of a relevance prior.
5. **Recipe.** In the existing Laplace/EP code:
   - Prior latent mean m = s·Hb.
   - Covariance K + c·H diag(σ²) Hᵀ.
   - Choose s ∈ {0, 0.5, 1} on validation.
   - c by training marginal likelihood, along with the other kernel hyperparameters.
   - Ablations: b = 0; b sign-randomised; b = train-split empirical-Bayes logistic fit; b = analyst.
   - Label use: train for hyperparameters and posterior; validation for s; b is pre-registered and label-free.
6. **Expected effect and failure modes.** Small (+0.1–0.4%p AUROC, speculative). It may double-count IQ, which the GP already learns. Effects in sparse regions do not move AUROC much.
7. **Scores.** Novelty 4, plausibility 3.
8. **Relation to the graph pipeline.** Modifies member (b). The graph is unaffected.
9. **Availability.** The existing JAX/optax GP code; no new packages.

#### Candidate 4. Analyst-in-the-loop feature engineering (CAAFE / OCTree / LLM-FE emulation) with missingness-semantics features
1. **Name.** Validation-gated knowledge features (VG-KF).
2. **Citations.** CAAFE, NeurIPS 2023 ([arXiv](https://arxiv.org/abs/2305.03403v5)); OCTree, NeurIPS 2024 ([arXiv](https://arxiv.org/abs/2406.08527v2)); LLM-FE, ICLR 2026 ([arXiv](https://arxiv.org/abs/2503.14434)).
3. **Core idea.** The analyst pre-registers K≤20 feature programs from column semantics and literature. A script accepts them per seed by greedy validation-gated forward selection. Optionally, a Level-B loop of up to 3 rounds uses train-only tree text and inner-CV feedback from a development seed.
4. **Why it fits.** Strong, knowable constructs exist:
   - VIQ−PIQ signed and absolute discrepancy;
   - WISC GAI−CPI (VCI+PRI vs WMI+PSI) where observed;
   - age-residualised motion (motion falls with age; fitted label-free);
   - site-centred FIQ;
   - test-type-harmonised IQ;
   - QC-fail count;
   - handedness laterality |score|.

   It also suits missingness semantics: indicators for *structural* (site-protocol) missingness are dropped as site proxies, while those for potentially *informative* missingness (e.g. FIQ untestable) are kept.
5. **Recipe.** Follow the Q3 protocol (Level A primary):
   ```text
   for seed: acc = []
     loop over candidates c not in acc:
       auc_c = val_AUROC(base(train[feats + acc + [c]]))
     add argmax if gain >= 0.005 and |acc| < 5
   ```
   - The base model is monotone XGBoost with fixed hyperparameters, or TabPFN v1.
   - Label use: train for fitting; validation for acceptance; feature programs label-free.
6. **Expected effect and failure modes.** 0 to +0.7%p (speculative). Trees already approximate many of these features. Risks: validation overfitting from many candidates (mitigated by δ, the cap and the placebo arm); site-proxy features.
7. **Scores.** Novelty 3, plausibility 3.
8. **Relation to the graph pipeline.** On top: append the features before feature propagation and the kNN graph.
9. **Availability.** No packages (`caafe` on PyPI needs OpenAI and is non-commercial; logic only).

#### Candidate 5. LLM-Lasso: trust-tuned knowledge penalties (and a principled ≤100-feature selector for TabPFN)
1. **Name.** LLM-Lasso logistic (LL-Logit).
2. **Citation.** LLM-Lasso, arXiv 2502.10648 v3 ([arXiv HTML](https://arxiv.org/html/2502.10648v3)).
3. **Core idea.** The analyst scores the importance I_j of all 118 columns (shared within one-hot groups). Then fit an L1-logistic model with penalty factors w_j = (1/I_j)^η, η ∈ {0,1,2,3}. η=0 is the plain-Lasso fallback; choose η on validation.
4. **Why it fits.** It differs from the tested Knowledge ARD in three ways: model class (sparse linear), continuous importances, and data-tuned trust with an explicit fallback. It also produces a defensible feature subset for TabPFN's cap.
5. **Recipe.**
   - Equivalent rescaling: x'_j = x_j / w_j, then `LogisticRegression(penalty="l1", solver="saga", C=C)`.
   - Grid over (C, η) on validation.
   - Ablations: permuted I, random I, train-estimated I (univariate train AUROC), uniform.
   - Label use: train for coefficients; validation for C and η; I pre-registered.
6. **Expected effect and failure modes.** The linear model gains 0–1%p and the ensemble ≈0–0.3%p (speculative). It may duplicate the ARD finding.
7. **Scores.** Novelty 3, plausibility 3.
8. **Relation to the graph pipeline.** On top, as a member or as a feature selector.
9. **Availability.** scikit-learn only.

#### Candidate 6. Knowledge pseudo-data with CLLM-style curation (equivalently, a Gouk–Gao data-prior)
1. **Name.** Curated knowledge pseudo-data (CKPD).
2. **Citations.** CLLM, ICML 2024 ([PMLR](https://proceedings.mlr.press/v235/seedat24a.html)); Gouk & Gao 2024 ([Edinburgh](https://www.research.ed.ac.uk/en/publications/automated-prior-elicitation-from-large-language-models-for-bayesi/)).
3. **Core idea.** Following Q3 rule 2, the analyst writes a zero-shot, label-free-conditioned generator from literature (class-conditional construct distributions, subtype mixture, motion coupling) and samples about 500 pseudo-rows. Curate them as CLLM does: keep samples the real-train-fitted model classifies with high confidence and low aleatoric uncertainty across boosting checkpoints. Add the kept rows with weight λ ∈ {0, 0.1, 0.3} chosen on validation.
4. **Why it fits.** It operationalises "knowledge as data", including an explicit subtype mixture, and it mirrors Gouk & Gao, whose prior is built from LLM-generated synthetic data.
5. **Recipe.**
   - Confidence c_i = mean over checkpoints t of p_t(y_i|x_i).
   - Aleatoric uncertainty a_i = mean over t of p_t(1−p_t).
   - Keep c_i > 0.5 and a_i < the median.
   - Label use: train for the curation model and final fit; validation for λ.
6. **Expected effect and failure modes.** ≈0 or negative (speculative). Curation keeps only "easy" points, which carry little information. The pseudo-data can encode wrong or ABIDE-derived beliefs.
7. **Scores.** Novelty 4, plausibility 2.
8. **Relation to the graph pipeline.** On top (augmenting the training set of XGBoost or BLR). Pseudo-rows have no graph neighbours; use the non-graph features.
9. **Availability.** numpy and xgboost.

#### Candidate 7. FeatLLM-style knowledge-only rule features
1. **Name.** Knowledge rules → linear (KR-Lin).
2. **Citation.** FeatLLM, ICML 2024 ([PMLR](https://proceedings.mlr.press/v235/han24f.html)).
3. **Core idea.** The analyst writes about 30 rules per class with thresholds expressed as train quantiles (e.g. "FIQ < q20(train)", computed label-free per seed). Five rule sets from different personas emulate FeatLLM's bagging. Fit an L2-logistic model per set on train and average them.
4. **Why it fits.** Cheap, interpretable, and diverse relative to trees, because rule boundaries are fixed by knowledge rather than greedy splits.
5. **Recipe.** As above. Label use: train for weights; validation for C and rule-set selection; rules label-free.
6. **Expected effect and failure modes.** Coarse; standalone AUROC probably around 0.65 (speculative), with a small ensemble contribution.
7. **Scores.** Novelty 3, plausibility 2.
8. **Relation to the graph pipeline.** On top.
9. **Availability.** scikit-learn.

#### Candidate 8. Domain-prior PFN trained on CPU ("ABIDE-SCM-PFN")
1. **Name.** Small PFN on a site-structured synthetic phenotype prior.
2. **Citations.** nanoTabPFN ([arXiv 2511.03634](https://arxiv.org/abs/2511.03634v1)); speedrun ([arXiv 2606.03681](https://arxiv.org/pdf/2606.03681)); PFNs, LC-PFN and ForecastPFN (from memory).
3. **Core idea.** Pretrain a 3-layer, d=64 transformer PFN in JAX on synthetic datasets drawn from a hierarchical SCM. The SCM has 20 site random effects, site-structured missing-not-at-random patterns, a latent-class subtype mixture, motion → QC coupling and nuisance features. Then predict ABIDE by conditioning on the 222 training rows.
4. **Why it fits.** It encodes the dataset's distinctive structure (structured missingness, site effects), which neither TabPFN v1's generic prior (trained without NaNs) nor the GP models.
5. **Recipe.**
   - Prior sampler in numpy; train/query masked transformer in JAX with optax AdamW.
   - 2–5k steps, batch 8–16, about 20–80 min on CPU (from the Q5 benchmark).
   - Choose the checkpoint and prior variant on validation.
   - Alternative: TabICL's PyPI prior code for the generic part.
   - Label use: ABIDE labels are used only as in-context train labels at inference; validation for checkpoint selection; prior hyperparameters label-free (no ABIDE-derived effect sizes).
6. **Expected effect and failure modes.** Likely at or below TabPFN v1 (speculative). Prior misspecification is the main risk, and CPU time can exceed the budget.
7. **Scores.** Novelty 5, plausibility 2.
8. **Relation to the graph pipeline.** A separate member.
9. **Availability.** JAX and optax (present); no weights needed.

#### Candidate 9. Manual weight transfer for HF-only TFMs (TabPFN v2, TabICL, TabDPT; license permitting)
1. **Name.** Out-of-band weights.
2. **Citations.**
   - Package facts as in Q1.
   - TabPFN v2: Hollmann et al., Nature 2025 (from memory).
   - TabICL: Qu et al., ICML 2025, arXiv 2502.05564 (from memory; the "Qu et al., 2025" prior is cited in [arXiv 2606.03681](https://arxiv.org/pdf/2606.03681)).
   - TabDPT: [arXiv 2410.18164](https://arxiv.org/abs/2410.18164).
3. **Core idea.** Download the checkpoint on a machine with HF access and move it into the sandbox (e.g. a GitHub release asset, which the sandbox can reach). Then point the package at the local file:
   - TabPFN 2.x: `TABPFN_MODEL_CACHE_DIR` (verified in the 2.0.9 source) or a `model_path` argument (verify the name in the installed version).
   - TabDPT: monkeypatch `TabDPTEstimator.download_weights` to return the local path.
   - TabICL: a local checkpoint path with auto-download disabled (the source references `allow_auto_download`).
4. **Why it fits.** TabPFN v2-class models are probably the strongest single learners at n=222.
5. **Recipe.** Same protocol as candidate 1.
6. **Expected effect and failure modes.** Possibly the largest single gain. But it may violate course rules or the weight licenses; TabPFN ≥2.5 is gated and must not be re-hosted.
7. **Scores.** Novelty 2, plausibility 4.
8. **Relation to the graph pipeline.** On top.
9. **Availability.** Packages on PyPI (verified); weights are HF-only.

#### Candidate 10. HyperFast (only if figshare is reachable)
1. **Name.** HyperFast hypernetwork classifier.
2. **Citations.** Bonet et al., "HyperFast: Instant Classification for Tabular Data", AAAI 2024, arXiv 2402.14335 (from memory). Package facts: [PyPI hyperfast 1.1.1](https://pypi.org/project/hyperfast/1.1.1/).
3. **Core idea.** A meta-trained hypernetwork emits a small MLP from the training set in one forward pass. It optionally fine-tunes with validation checkpoint selection (`finetuning_max_epochs` in the source).
4. **Why it fits.** Another pretrained in-context learner with a different inductive bias from TabPFN.
5. **Recipe.** First test reachability with `curl -sIL https://figshare.com/ndownloader/files/43484094`. Then install `hyperfast==1.1.1` with `scikit-learn<1.7` in a separate venv.
6. **Expected effect and failure modes.** Uncertain. Internal mean imputation discards structure, so pre-impute.
7. **Scores.** Novelty 2, plausibility 2.
8. **Relation to the graph pipeline.** On top.
9. **Availability.** Weights on figshare (blocked in my sandbox); CC BY-NC 4.0.

#### Candidate 11. TabR / TabM via pytabkit (low priority)
1. **Name.** Retrieval or MLP-ensemble deep tabular baselines.
2. **Citations.** TabR, ICLR 2024 (from memory); TabM, ICLR 2025, arXiv 2410.24210 (from memory). Package: [PyPI pytabkit 1.8.0](https://pypi.org/project/pytabkit/1.8.0/).
3. **Core idea.** Train-from-scratch deep models with validation early stopping.
4. **Why it fits.** Only TabM adds diversity. TabR ≈ ModernNCA, which was neutral.
5. **Recipe.** `TabR_S_D_Classifier` or `TabM_D_Classifier` on FP-imputed features; validation for early stopping.
6. **Expected effect and failure modes.** Neutral; n=222 is small for MLPs.
7. **Scores.** Novelty 1, plausibility 2.
8. **Relation to the graph pipeline.** On top.
9. **Availability.** PyPI, Apache-2.0, needs torch (shared with candidate 1).

### Gaps
- None of the expected-effect sizes above is measured on ABIDE. All are speculative priors for planning.
- The relative ranks of candidates 2–5 are close. Run candidate 1 first: it unlocks a fast in-context learner for the rest.
- The analyst's elicited coefficients and rules must be sourced to non-ABIDE literature during execution. This research did not compile clinical effect-size citations (out of scope and unverified here).
