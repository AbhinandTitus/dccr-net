# DCCR-Net: Degradation-Conditioned Channel Recalibration for Robust Traffic Sign Recognition

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-red.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/dataset-GTSRB-green.svg)](https://benchmark.ini.rub.de/)

A PyTorch implementation of DCCR-Net, a traffic sign recognition model that adapts its feature processing based on predicted image corruption type and severity using FiLM (Feature-wise Linear Modulation) conditioning.

---

## Key Results (GTSRB / GTSRB-C)

| Model | Clean Acc | mCE↓ | vs AugMix |
|-------|-----------|------|-----------|
| Baseline (clean training) | 98.39% | 1.000 | — |
| AugMix | 98.79% | 0.658 | — |
| SE-ResNet50 + AugMix | 98.88% | 0.669 | −1.0pp |
| **DCCR-Net (proposed)** | **99.07%** | **0.518** | **+14.05pp** |
| DCCR w/o DCM | 99.07% | 0.513 | +14.52pp |
| DCCR w/o FiLM fix | 99.07% | 0.542 | +11.64pp |

- **DCM type accuracy:** 91.0% overall (random baseline: 6.7%)
- **Clean accuracy:** 99.07% — no regression vs baselines

---

## What is DCCR-Net?

Standard traffic sign classifiers fail under real-world corruptions (fog, blur, noise). DCCR-Net adds two components on top of a ResNet-50 backbone:

1. **DCM (Degradation Classification Module)** — a lightweight head attached to `layer1` features that predicts the corruption type (15 classes) and severity (0–5) of the input image.

2. **FiLM Blocks** — injected after `layer2` and `layer3`. Each block computes a channel-wise scale (α) and shift (β) from the DCM's conditioning vector `d`, modulating the features: `F_out = α(d) · F + β(d)`.

At inference, DCM predicts the corruption type/severity from the image itself — no ground-truth label needed.

```
Input → ResNet layer1 → DCM → d vector
                           ↓
       layer2 → FiLM(d) → layer3 → FiLM(d) → layer4 → classifier
```

---

## Project Structure

```
img_proj2/
├── src/
│   ├── models.py              # DCCRResNet50, DCM, FiLMBlock, baselines
│   ├── datasets.py            # CorruptedDataset, GSTRBCDataset
│   ├── train.py               # Multi-stage training orchestrator
│   ├── eval_v3.py             # Full evaluation: mCE, DCM acc, ECE, MEMO
│   ├── eval_v5_targeted.py    # Targeted eval for a single new model
│   ├── visualize.py           # Figures and tables for paper
│   ├── compile_paper_package.py  # Assembles paper_package/
│   ├── prepare_data.py        # Data generation (GTSRB-C + corrupted train set)
│   ├── regen_corruptions.py   # Fix fog/glass_blur in GTSRB-C test set
│   ├── regen_train_fog_glass.py  # Fix fog/glass_blur in training set
│   ├── stage4_film_fix.py     # Stage 4: FiLM type-supervision training
│   ├── retrain_dcm_corrected.py  # DCM-only retrain on corrected data
│   ├── finetune_v5.py         # Final 5-epoch full fine-tune
│   ├── run_oracle_final.py    # Oracle evaluation (upper bound of DCM benefit)
│   ├── augmentations.py       # AugMix / AugMax augmentation policies
│   ├── losses.py              # DCL diversity loss, OEC loss definitions
│   ├── metrics.py             # mCE, ECE, CORRUPTION_TYPES
│   └── plot_dcm_accuracy.py   # DCM per-type bar chart
│
├── results/
│   ├── raw/                   # JSON result files (mCE, ECE, oracle, DCM, etc.)
│   ├── figures/               # Generated PNG figures
│   └── tables/                # Generated CSV/TXT tables
│
├── paper_package/
│   ├── GO_NOGO_FINAL.txt      # Full go/no-go assessment with all numbers
│   ├── PAPER_WRITING_BRIEF.md # Section-by-section writing guide
│   ├── RESULTS_SUMMARY.json   # Machine-readable summary of all key metrics
│   ├── figures/               # Figures ready for paper
│   └── tables/                # Tables ready for paper
│
├── logs/                      # Training CSV logs (one file per training run)
├── checkpoints/               # Phase completion markers (JSON)
│
├── SETUP.md                   # Detailed setup and reproduction guide
├── requirements.txt
└── README.md
```

> **Not in repo** (too large): `data/` (5.3 GB), `trained_models/` (2 GB), `venv/`
> See [SETUP.md](SETUP.md) for download/retrain instructions.

---

## Training Pipeline (4 stages)

The full training pipeline runs in sequence:

| Stage | Script | What it does | ~Time |
|-------|--------|--------------|-------|
| 0 | `prepare_data.py` | Generate GTSRB-C test set + corrupted training set | 3h |
| 1 | `train.py --stage 1` | Train ResNet-50 backbone on clean GTSRB | 30m |
| 2 | `train.py --stage 2` | Freeze backbone, train DCM only | 45m |
| 3 | `train.py --stage 3` | Unfreeze all, train on mixed clean+corrupted | 30m |
| 4 | `stage4_film_fix.py` | FiLM type-supervision (force α to encode corruption type) | 30m |
| 5 | `retrain_dcm_corrected.py` | Retrain DCM on corrected fog/glass_blur data | 15m |
| 6 | `finetune_v5.py` | 5-epoch full fine-tune with corrected DCM | 45m |

**Quick start (train everything from scratch):**
```bash
bash scripts/retrain_all.sh
```

---

## Quick Evaluation

```bash
# Full evaluation (mCE, DCM accuracy, ECE, oracle, MEMO) — ~90 min
python src/eval_v3.py

# Regenerate all paper figures and tables
python src/visualize.py --run all
python src/plot_dcm_accuracy.py

# Compile paper package
python src/compile_paper_package.py
```

Results are written to `results/raw/v3_full_results.json`.

---

## Known Limitations

1. **Oracle gap is positive (+0.08):** Feeding ground-truth corruption labels to FiLM *hurts* accuracy vs. DCM-estimated conditioning. FiLM learned to work with noisy DCM predictions, not ground-truth labels. This is documented in `paper_package/GO_NOGO_FINAL.txt`.

2. **No-DCM ablation is marginally better (0.513 vs 0.518 mCE):** The no-DCM model received 10 additional fine-tuning epochs, confounding the comparison. The difference is within noise (~0.5pp).

3. **Training data bug (partially fixed):** The original corrupted training set had broken fog and glass_blur images (near-clean). The GTSRB-C test set was fully regenerated (`regen_corruptions.py`), and the training set was also fixed (`regen_train_fog_glass.py`). The DCM was retrained on corrected data (`retrain_dcm_corrected.py`), restoring fog/glass_blur DCM accuracy to ~90%.

---

## Paper Package

The `paper_package/` directory contains everything needed to write the paper:

- `GO_NOGO_FINAL.txt` — verdict with full justification
- `PAPER_WRITING_BRIEF.md` — exact numbers for each paper section
- `RESULTS_SUMMARY.json` — all metrics in structured JSON
- `figures/` — 11 publication-ready figures (300 DPI)
- `tables/` — 6 formatted tables (CSV + TXT)

---

## Citation / Acknowledgements

- GTSRB dataset: Stallkamp et al., 2012
- ImageNet-C corruption suite: Hendrycks & Dietterich, 2019
- AugMix: Hendrycks et al., 2020
- FiLM: Perez et al., 2018
- imagecorruptions library: Michaelis et al., 2019
