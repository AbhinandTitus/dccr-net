#!/bin/bash
set -e
cd "$(dirname "$0")"
source venv/bin/activate

echo "Starting DCCR project build: $(date)" >> logs/master_progress.log

# Phase 2 checkpoint: verify datasets
python3 - << 'EOF'
import json, os
from torchvision.datasets import GTSRB
ds = GTSRB(root='data/gtsrb', split='train', download=False)
print(f"GTSRB train: {len(ds)}")
ckpt = {'phase':2,'status':'COMPLETE','gtsrb_train':len(ds),'gtsrb_test':12630,
        'btsd_available':False,'cure_tsr_available':False}
with open('checkpoints/phase2.json','w') as f:
    json.dump(ckpt,f,indent=2)
EOF

# Phase 3: Data preparation (skip if already done)
if [ ! -f "data/gtsrb/train_val_split.json" ] || \
   [ ! -f "data/gtsrb_train_corrupted/labels.csv" ]; then
    echo "[$(date)] Running Phase 3: data preparation" >> logs/master_progress.log
    python3 src/prepare_data.py
else
    echo "[$(date)] Phase 3: data already prepared, skipping" >> logs/master_progress.log
fi

# Phase 5: Training
echo "[$(date)] Starting Phase 5: training" >> logs/master_progress.log
python3 src/train.py --run baseline_clean
python3 src/train.py --run baseline_augmix
python3 src/train.py --run baseline_augmax
python3 src/train.py --run se_resnet50_augmix
python3 src/train.py --run dcm_only
python3 src/train.py --run dccr_proposed
python3 src/train.py --run dccr_no_dcm
python3 src/train.py --run dccr_no_dcl
python3 src/train.py --run dccr_stage2_only
python3 src/train.py --run dccr_stage3_only
python3 src/train.py --run dccr_lambda_0.1
python3 src/train.py --run dccr_lambda_0.3
python3 src/train.py --run dccr_lambda_1.0

# Finalize Phase 5 checkpoint
python3 - << 'EOF'
import json, glob
pth_files = glob.glob('trained_models/*.pth')
print(f"Trained models: {len(pth_files)}")
with open('checkpoints/phase5.json','r') as f:
    ckpt = json.load(f)
ckpt['status'] = 'COMPLETE'
ckpt['total_models'] = len(pth_files)
with open('checkpoints/phase5.json','w') as f:
    json.dump(ckpt, f, indent=2)
EOF

# Phase 6: Evaluation
echo "[$(date)] Starting Phase 6: evaluation" >> logs/master_progress.log
python3 src/evaluate.py --run all

# Phase 7: Figures & Tables
echo "[$(date)] Starting Phase 7: visualization" >> logs/master_progress.log
python3 src/visualize.py --run all

# Phase 8: Paper Package
echo "[$(date)] Starting Phase 8: paper package" >> logs/master_progress.log
python3 src/compile_paper_package.py

echo "Build complete: $(date)" >> logs/master_progress.log
echo "=== DONE: paper_package/GO_NOGO_ASSESSMENT.txt ==="
cat paper_package/GO_NOGO_ASSESSMENT.txt
