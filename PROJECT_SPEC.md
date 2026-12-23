# PROJECT_SPEC.md — RepWave-Stem ViT-Tiny

## 1. Goal & Architecture
- **Objective:** Data-efficient from-scratch Vision Transformer for small-sample industrial surface defect classification (with cross-domain validation).
- **Backbone:** ViT-Tiny (`depth=12`, `embed_dim=192`, `num_heads=3`, `mlp_ratio=4.0`, input `224×224` → `14×14 = 196` tokens, `pretrained=False`).
- **Proposed Stem (`RepWave-Stem`):**
  - Haar 2D DWT multi-frequency decomposition (LL, LH, HL, HH) replacing naive patchify.
  - `RepDWBlock` with multi-branch training topology and exact `switch_to_deploy()` re-parameterization for single-branch inference.
  - `ConditionalPosCue` (depthwise positional cue) injecting local spatial inductive bias before Transformer blocks.
- **Baselines (all `pretrained=False`):**
  - Vanilla ViT-Ti
  - Early-Conv ViT-Ti
  - Swin-Tiny
  - ConvNeXt-Tiny

## 2. Datasets
- **Primary (Industrial Surface Defects):**
  - `NEU-DET` (6 classes)
  - `GC10-DET` (10 classes)
- **Secondary (Cross-Domain):**
  - `DermaMNIST` (via `medmnist`)
  - `CIFAR-100` (via `torchvision`)
- **Rule:** Never invent local dataset paths or metrics. Missing datasets must raise explicit errors; local smoke tests use synthetic tensors only.

## 3. Experimental Protocol
- **Cross-Validation:** 5-fold stratified CV (`seed`-locked, deterministic splits).
- **Data Efficiency:** Nested label budgets (`10%`, `25%`, `50%`, `100%` of each training fold).
- **Compute Parity:** Equal total optimizer steps across label budgets and compared models.
- **Training Mode:** From-scratch only (`pretrained=False`), FP16 AMP on GPU (Colab T4 / Kaggle 2xT4 or P100).
- **Local Verification:** CPU-safe unit tests only (i5 8th Gen, 8GB RAM, no usable CUDA).

## 4. Repository Layout
- `src/models/` — `RepWave-Stem`, ViT-Ti variants, baseline wrappers
- `src/data/` — dataset loaders, stratified 5-fold & nested budget splitters
- `src/utils/` — seeding, AMP train/eval loops, metrics, profiling (`thop`)
- `tests/` — CPU-safe pytest suite (shapes, deploy equivalence, splits)
- `notebooks/` — Colab/Kaggle GPU training & analysis notebooks
- `configs/` — experiment configuration files
- `results/` — logs, tables, figures (weights `results/*.pt` gitignored)

## 5. Evaluation & Reporting
- Metrics: Top-1 accuracy, macro-F1, params, FLOPs/MACs, CPU/GPU inference latency (post `switch_to_deploy()`).
- Artifacts: Per-fold and mean ± std summaries across budgets; paired statistical tests via `scipy`.
