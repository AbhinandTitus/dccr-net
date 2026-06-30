#!/usr/bin/env bash
# run_fix.sh — FiLM v2 Fix Run (Phases A→E)
# Usage: bash run_fix.sh [--skip-training]
set -e
cd "$(dirname "$0")"
source venv/bin/activate

SKIP_TRAINING=0
[[ "$1" == "--skip-training" ]] && SKIP_TRAINING=1

echo "======================================================"
echo "DCCR-Net Fix Run — $(date)"
echo "======================================================"

# ── Phase B: Training ──────────────────────────────────────
if [[ $SKIP_TRAINING -eq 0 ]]; then
    echo "[Phase B] Training all DCCR models (three-stage)..."

    # Proposed model first — generates shared stage1 and stage2 checkpoints
    python3 src/train.py --run dccr_proposed

    # Ablations reuse stage1 backbone checkpoint
    python3 src/train.py --run dcm_only
    python3 src/train.py --run dccr_no_dcm
    python3 src/train.py --run dccr_no_dcl
    python3 src/train.py --run dccr_stage2_only
    python3 src/train.py --run dccr_stage3_only
    python3 src/train.py --run dccr_lambda_0.1
    python3 src/train.py --run dccr_lambda_0.3
    python3 src/train.py --run dccr_lambda_1.0

    echo "[Phase B] Training complete."
fi

# ── Phase C: Evaluation ────────────────────────────────────
echo "[Phase C] Running evaluations..."
python3 src/evaluate.py
echo "[Phase C] Evaluation complete."

# ── Phase D: Figures + Tables ──────────────────────────────
echo "[Phase D] Generating figures and tables..."
python3 src/visualize.py
echo "[Phase D] Done."

# ── Phase E: Paper Package ─────────────────────────────────
echo "[Phase E] Compiling paper package..."
python3 src/compile_paper_package.py
echo "[Phase E] Done."

echo ""
echo "======================================================"
echo "Fix run complete. See paper_package/GO_NOGO_ASSESSMENT.txt"
echo "======================================================"
