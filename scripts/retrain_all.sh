#!/usr/bin/env bash
# =============================================================================
# scripts/retrain_all.sh — Full DCCR-Net Training + Evaluation Pipeline
#
# Runs all training stages in order and produces paper_package/ artifacts.
# Expected total runtime on RTX 3060 Laptop 6GB: ~18–24 hours.
#
# Usage
# -----
#   bash scripts/retrain_all.sh            # full pipeline
#   bash scripts/retrain_all.sh --eval-only  # skip training, rerun eval+figures
#
# Prerequisites
# -------------
#   1. Virtual environment at ./venv (created via: python3 -m venv venv)
#   2. pip install -r requirements.txt
#   3. python src/patch_imagecorruptions.py
#   4. GTSRB data downloaded to data/gtsrb/
#   5. GTSRB-C generated (python src/prepare_data.py)
#   6. Fog/glass_blur regenerated (python src/regen_corruptions.py &&
#                                   python src/regen_train_fog_glass.py)
#
# Output checkpoints (trained_models/)
# -------------------------------------
#   Stage 0  baseline_clean.pth
#   Stage 1  baseline_augmix.pth, se_resnet50_augmix.pth
#   Stage 2  dcm_only.pth, dccr_stage2_only.pth
#   Stage 3  dccr_stage3_only.pth
#   Stage 4  dccr_film_fixed.pth  (Stage4 FiLM supervision)
#   Stage 5  dccr_final_proposed.pth, dccr_no_dcm_ablation.pth
#   Stage 6  dccr_v5_final.pth    (v5: corrected DCM + 5-epoch finetune)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

# ── Parse args ────────────────────────────────────────────────────────────────
EVAL_ONLY=0
[[ "${1:-}" == "--eval-only" ]] && EVAL_ONLY=1

# ── Activate venv ─────────────────────────────────────────────────────────────
if [[ ! -f venv/bin/activate ]]; then
    echo "ERROR: venv not found. Run: python3 -m venv venv && pip install -r requirements.txt"
    exit 1
fi
source venv/bin/activate

LOG_DIR="logs"
mkdir -p "$LOG_DIR" paper_package trained_models checkpoints

TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
echo "========================================"
echo "DCCR-Net Full Pipeline — $TIMESTAMP"
echo "EVAL_ONLY=$EVAL_ONLY"
echo "========================================"

# ── Helper ────────────────────────────────────────────────────────────────────
run_step() {
    local label="$1"; shift
    echo ""
    echo "--- [$label] $(date '+%H:%M:%S') ---"
    "$@"
    echo "--- [$label] DONE ---"
}

# =============================================================================
# TRAINING STAGES (skipped if --eval-only)
# =============================================================================
if [[ $EVAL_ONLY -eq 0 ]]; then

    # Stage 0: Clean baseline
    run_step "Stage0: baseline_clean" \
        python src/train.py --run baseline_clean

    # Stage 1: AugMix baselines
    run_step "Stage1a: baseline_augmix" \
        python src/train.py --run baseline_augmix

    run_step "Stage1b: se_resnet50_augmix" \
        python src/train.py --run se_resnet50_augmix

    # Stage 2: DCM + Stage2 ablation
    # Note: dccr_proposed must run first — generates shared stage1 backbone ckpt
    run_step "Stage2a: dccr_proposed (generates stage1/stage2 ckpts)" \
        python src/train.py --run dccr_proposed

    run_step "Stage2b: dcm_only" \
        python src/train.py --run dcm_only

    run_step "Stage2c: dccr_stage2_only" \
        python src/train.py --run dccr_stage2_only

    # Stage 3: Full-finetune ablations
    run_step "Stage3a: dccr_stage3_only" \
        python src/train.py --run dccr_stage3_only

    # Stage 4: FiLM supervision (train FiLMTypeHead on alpha2/alpha3)
    run_step "Stage4: stage4_film_fix" \
        python src/stage4_film_fix.py

    # Stage 5: Final proposed + No-DCM ablation
    run_step "Stage5a: train_final_proposed" \
        python src/train_final_proposed.py

    run_step "Stage5b: train_no_dcm_ablation" \
        python src/train_no_dcm_ablation.py

    # Stage 6: v5 pipeline (corrected DCM + 5-epoch finetune)
    run_step "Stage6a: regen_train_fog_glass" \
        python src/regen_train_fog_glass.py

    run_step "Stage6b: retrain_dcm_corrected (10 epochs, DCM-only)" \
        python src/retrain_dcm_corrected.py

    run_step "Stage6c: finetune_v5 (5 epochs, full model)" \
        python src/finetune_v5.py

fi

# =============================================================================
# EVALUATION
# =============================================================================
run_step "Eval: full GTSRB-C evaluation (v3/v4 models)" \
    python src/eval_v3.py

run_step "Eval: no_film_fix ablation mCE" \
    python src/eval_no_film_fix.py

run_step "Eval: v5 targeted evaluation + oracle" \
    python src/eval_v5_targeted.py

# =============================================================================
# FIGURES + PAPER PACKAGE
# =============================================================================
run_step "Figures: visualize.py" \
    python src/visualize.py --run all

run_step "Figures: DCM accuracy bar chart" \
    python src/plot_dcm_accuracy.py

run_step "Paper: compile_paper_package.py" \
    python src/compile_paper_package.py

echo ""
echo "========================================"
echo "Pipeline complete: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Results: paper_package/GO_NOGO_FINAL.txt"
echo "========================================"
cat paper_package/GO_NOGO_FINAL.txt
