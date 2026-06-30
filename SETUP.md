# DCCR-Net — Setup & Reproduction Guide

This guide covers everything a new user needs to reproduce the results from scratch on a new machine.

---

## 1. System Requirements

- **GPU:** NVIDIA GPU with ≥ 6 GB VRAM (tested on RTX 3060 Laptop 6GB)
- **CUDA:** 12.1 (matches the torch build in requirements.txt)
- **Python:** 3.10 or 3.11
- **Disk:** ~15 GB free (5.3 GB data + 2 GB models + 6.8 GB venv)
- **RAM:** ≥ 16 GB recommended (data loading uses 4 workers)

---

## 2. Environment Setup

```bash
# Clone the repo
git clone git@github.com:AbhinandTitus/dccr-net.git
cd dccr-net

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# IMPORTANT: patch imagecorruptions for numpy 2.0 compatibility
# (The library uses removed np.float_ and deprecated scikit-image kwargs)
python src/patch_imagecorruptions.py
```

> **CPU-only machines:** Replace the torch line in requirements.txt with:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
> Training will be very slow (~10× longer per epoch).

---

## 3. Data Preparation

### 3.1 GTSRB (base dataset)

```bash
# Auto-downloaded by torchvision on first run
python -c "from torchvision.datasets import GTSRB; GTSRB('data/gtsrb', split='train', download=True)"
python -c "from torchvision.datasets import GTSRB; GTSRB('data/gtsrb', split='test', download=True)"
```

### 3.2 GTSRB-C (corrupted test set)

```bash
# Generate all 15 corruption types × 5 severities (≈3 hours)
python src/prepare_data.py
```

This creates:
- `data/gtsrb_c/` — 947,250 corrupted test images + `index.json`
- `data/gtsrb_train_corrupted/` — corrupted training images + `labels.csv`
- `data/gtsrb/train_val_split.json` — 80/20 train/val split by track ID

### 3.3 Fix fog and glass_blur (REQUIRED)

The `imagecorruptions` library had a bug affecting fog and glass_blur. After generating the dataset, regenerate those two types:

```bash
# Fix GTSRB-C test set (fog + glass_blur, all 5 severities)
python src/regen_corruptions.py

# Fix corrupted training set
python src/regen_train_fog_glass.py
```

---

## 4. Training Pipeline

Run stages in order. Each stage builds on the previous checkpoint.

```bash
# === Stage 1: Train clean ResNet-50 backbone ===
python src/train.py --stage 1
# Output: trained_models/dccr_stage1_backbone.pth
# Expected: clean val acc ≈ 99%

# === Stage 2: Freeze backbone, train DCM only ===
python src/train.py --stage 2
# Output: trained_models/dccr_stage2_film.pth
# Expected: DCM train type acc > 30%

# === Stage 3: Unfreeze all, train on mixed clean+corrupted ===
python src/train.py --stage 3
# Output: trained_models/dccr_proposed_v3.pth
# Expected: clean val acc ≈ 99%, mCE improving

# === Stage 4: FiLM type-supervision fix ===
python src/stage4_film_fix.py
# Output: trained_models/dccr_film_fixed.pth
# Expected: film_type_acc ≈ 97-98%

# === Stage 5: Final fine-tune (no DCL) ===
python src/train_final_proposed.py
# Output: trained_models/dccr_final_proposed.pth
# Expected: clean val acc ≈ 99.07%

# === Stage 6: Retrain DCM on corrected fog/glass_blur data ===
python src/retrain_dcm_corrected.py
# Output: trained_models/dccr_dcm_corrected.pth
# Expected: fog DCM acc > 80%, glass_blur > 80%

# === Stage 7: Final fine-tune with corrected DCM ===
python src/finetune_v5.py
# Output: trained_models/dccr_v5_final.pth  ← PRIMARY MODEL
# Expected: clean val acc ≈ 99.09%
```

**Or run everything in one shot:**
```bash
bash scripts/retrain_all.sh 2>&1 | tee logs/full_retrain.log
```

### Ablation models

```bash
python src/train_no_dcm_ablation.py   # → trained_models/dccr_no_dcm_ablation.pth
python src/eval_no_film_fix.py         # measures dccr_proposed_v3 mCE with corrected data
```

### Baselines

All baselines are trained by `src/train.py` with different config flags. See `src/train.py --help`.

---

## 5. Evaluation

```bash
# Full evaluation (mCE, oracle, DCM accuracy, ECE, MEMO, CURE-TSR)
# Runtime: ~90 min on RTX 3060
python src/eval_v3.py

# Quick targeted eval for a single model (e.g. after retraining dccr_v5_final)
python src/eval_v5_targeted.py
```

Output: `results/raw/v3_full_results.json`

---

## 6. Paper Package

```bash
# Rebuild all result files from v3_full_results.json
python src/rebuild_result_files.py

# Generate all figures and tables
python src/visualize.py --run all
python src/plot_dcm_accuracy.py

# Compile paper_package/
python src/compile_paper_package.py
```

Output: `paper_package/` with figures, tables, RESULTS_SUMMARY.json, GO_NOGO_FINAL.txt

---

## 7. Key File Paths

| File | Description |
|------|-------------|
| `trained_models/dccr_v5_final.pth` | Best model (corrected DCM, FiLM-fixed, no DCL) |
| `trained_models/dccr_final_proposed.pth` | v4 model (before DCM correction) |
| `trained_models/dccr_proposed_v3.pth` | Pre-Stage4 checkpoint (ablation baseline) |
| `results/raw/v3_full_results.json` | All evaluation metrics |
| `paper_package/GO_NOGO_FINAL.txt` | Full verdict with detailed analysis |
| `paper_package/PAPER_WRITING_BRIEF.md` | Number-by-number writing guide |
| `logs/*.csv` | Per-epoch training curves for all runs |

---

## 8. Reproducing Specific Results

### mCE = 0.514 for dccr_v5_final

1. Complete stages 1–7 above
2. Run `python src/eval_v5_targeted.py`
3. Check output: `[V5Eval] dccr_v5_final mCE = 0.5141`

### DCM accuracy = 91.0%

Requires corrected fog/glass_blur training data (step 3.3) and DCM retrain (stage 6).
Verify with `python src/eval_v3.py` → section D output.

### Oracle gap = +0.08 (oracle worse than estimated)

This is expected and documented. Oracle feed of ground-truth labels disrupts the FiLM
blocks which learned from noisy DCM predictions. See `paper_package/GO_NOGO_FINAL.txt`
for full analysis.

---

## 9. Environment Notes

- Always use `venv/bin/python3` (or activate the venv), NOT system `python3`
- The imagecorruptions patch (`src/patch_imagecorruptions.py`) must be re-applied after any `pip install`
- All scripts assume they are run from the project root (`img_proj2/`)
- Random seed is 42 throughout; results should be reproducible within hardware precision
