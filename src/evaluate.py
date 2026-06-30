"""
Evaluation pipeline for DCCR-Net project.
Usage: python3 src/evaluate.py --run all
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import GTSRB
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import build_model, DCCRResNet50
from src.datasets import (
    GTSRBClean, GTSRBCDataset, CURETSRDataset, BTSDDataset,
    get_test_transform, CORRUPTION_TYPES
)
from src.metrics import (
    top1_accuracy, top5_accuracy, compute_ece, compute_reliability_data,
    compute_mce, severity_mae, macro_f1, CORRUPTION_TYPES as CORR_TYPES
)


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 128
NUM_WORKERS = 4
PIN_MEMORY = torch.cuda.is_available()
DATA_ROOT = 'data'
GTSRB_ROOT = 'data/gtsrb'
GTSRB_C_ROOT = 'data/gtsrb_c'
MODELS_DIR = 'trained_models'
RESULTS_RAW = 'results/raw'
LOGS_DIR = 'logs'

os.makedirs(RESULTS_RAW, exist_ok=True)


def log_progress(msg: str):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line)
    with open(os.path.join(LOGS_DIR, 'master_progress.log'), 'a') as f:
        f.write(line + '\n')


def load_model(run_name: str) -> Optional[nn.Module]:
    path = os.path.join(MODELS_DIR, f'{run_name}.pth')
    if not os.path.exists(path):
        log_progress(f"WARNING: model not found: {path}")
        return None
    model = build_model(run_name)
    ckpt = torch.load(path, map_location=DEVICE)
    state = ckpt.get('model_state', ckpt)
    model.load_state_dict(state, strict=False)
    model.to(DEVICE)
    model.eval()
    return model


def get_gtsrb_test_loader():
    ds = GTSRB(root=GTSRB_ROOT, split='test', download=False,
               transform=get_test_transform(64))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)


@torch.no_grad()
def eval_model_on_loader(model: nn.Module, loader: DataLoader):
    """Returns all logits, probs, labels as numpy arrays."""
    all_logits, all_labels = [], []
    for batch in loader:
        imgs, labels = batch[0], batch[1]
        imgs = imgs.to(DEVICE)
        out = model(imgs)
        logits = out[0] if isinstance(out, (list, tuple)) else out
        all_logits.append(logits.cpu())
        all_labels.append(labels)
    all_logits = torch.cat(all_logits, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_probs = torch.softmax(torch.tensor(all_logits), dim=1).numpy()
    return all_logits, all_probs, all_labels


# ---------------------------------------------------------------------------
# Evaluation Set A: GTSRB Clean
# ---------------------------------------------------------------------------
def eval_clean(model_names):
    log_progress("=== Eval Set A: GTSRB Clean ===")
    loader = get_gtsrb_test_loader()
    results = {}
    for name in model_names:
        model = load_model(name)
        if model is None:
            continue
        logits, probs, labels = eval_model_on_loader(model, loader)
        t1 = float((logits.argmax(1) == labels).mean())
        t5 = float((np.argsort(logits, axis=1)[:, -5:] == labels[:, None]).any(1).mean())
        ece = compute_ece(probs, labels)
        results[name] = {'top1': t1, 'top5': t5, 'ece': ece}
        log_progress(f"  {name}: top1={t1:.4f} top5={t5:.4f} ece={ece:.4f}")
    out_path = os.path.join(RESULTS_RAW, 'clean_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Evaluation Set B: GTSRB-C
# ---------------------------------------------------------------------------
def eval_gtsrb_c(model_names, baseline_name='baseline_clean'):
    log_progress("=== Eval Set B: GTSRB-C ===")

    # First pass: collect baseline accuracies
    all_results = {}
    for name in model_names:
        model = load_model(name)
        if model is None:
            all_results[name] = {}
            continue
        model_accs = {}
        for corr_type in CORR_TYPES:
            model_accs[corr_type] = {}
            for sev in range(1, 6):
                corr_dir = os.path.join(GTSRB_C_ROOT, corr_type,
                                         f'severity_{sev}')
                if not os.path.isdir(corr_dir) or len(os.listdir(corr_dir)) == 0:
                    model_accs[corr_type][sev] = 0.0
                    continue
                ds = GTSRBCDataset(GTSRB_C_ROOT, corr_type, sev,
                                    get_test_transform(64))
                if len(ds) == 0:
                    model_accs[corr_type][sev] = 0.0
                    continue
                loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                                    num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
                logits, probs, labels = eval_model_on_loader(model, loader)
                acc = float((logits.argmax(1) == labels).mean())
                model_accs[corr_type][sev] = acc
        all_results[name] = model_accs
        log_progress(f"  {name}: done GTSRB-C sweep")

    # Compute mCE for each model
    baseline_accs = all_results.get(baseline_name, {})
    mce_results = {}
    for name, model_accs in all_results.items():
        if not model_accs:
            continue
        mce, ce_per = compute_mce(model_accs, baseline_accs)
        worst_case = min(
            model_accs.get(c, {}).get(5, 0.0) for c in CORR_TYPES
        )
        per_sev = {}
        for sev in range(1, 6):
            accs_at_sev = [model_accs.get(c, {}).get(sev, 0.0)
                           for c in CORR_TYPES]
            per_sev[sev] = float(np.mean(accs_at_sev))
        mce_results[name] = {
            'mCE': mce,
            'CE_per_corruption': ce_per,
            'accs': model_accs,
            'worst_case_acc': worst_case,
            'per_severity_avg': per_sev,
        }
        log_progress(f"  {name}: mCE={mce:.4f} worst={worst_case:.4f}")

    out_path = os.path.join(RESULTS_RAW, 'gtsrb_c_results.json')
    with open(out_path, 'w') as f:
        json.dump(mce_results, f, indent=2)
    return mce_results


# ---------------------------------------------------------------------------
# Evaluation Set C: Oracle
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_oracle():
    log_progress("=== Eval Set C: Oracle ===")
    model = load_model('dccr_proposed')
    if model is None or not isinstance(model, DCCRResNet50):
        return {}
    model_accs = {}
    for c_idx, corr_type in enumerate(CORR_TYPES):
        model_accs[corr_type] = {}
        for sev in range(1, 6):
            corr_dir = os.path.join(GTSRB_C_ROOT, corr_type, f'severity_{sev}')
            if not os.path.isdir(corr_dir):
                model_accs[corr_type][sev] = 0.0
                continue
            ds = GTSRBCDataset(GTSRB_C_ROOT, corr_type, sev, get_test_transform(64))
            if len(ds) == 0:
                model_accs[corr_type][sev] = 0.0
                continue
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
            correct = total = 0
            for batch in loader:
                imgs, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
                B = imgs.size(0)
                oracle_type = torch.full((B,), c_idx, dtype=torch.long,
                                          device=DEVICE)
                oracle_sev = torch.full((B,), float(sev), device=DEVICE)
                out = model(imgs, oracle_deg_type=oracle_type, oracle_sev=oracle_sev)
                logits = out[0]
                correct += (logits.argmax(1) == labels).sum().item()
                total += B
            model_accs[corr_type][sev] = correct / max(total, 1)
        log_progress(f"  Oracle {corr_type}: done")

    # Load baseline for mCE
    ckpt_path = os.path.join(RESULTS_RAW, 'gtsrb_c_results.json')
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            prev = json.load(f)
        raw_baseline = prev.get('baseline_clean', {}).get('accs', {})
        # JSON keys are strings; convert severity keys to int
        baseline_accs = {
            c: {int(k): v for k, v in sev_dict.items()}
            for c, sev_dict in raw_baseline.items()
        }
    else:
        baseline_accs = {}

    mce, ce_per = compute_mce(model_accs, baseline_accs)
    result = {'mCE': mce, 'CE_per_corruption': ce_per, 'accs': model_accs}
    out_path = os.path.join(RESULTS_RAW, 'oracle_results.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    log_progress(f"  Oracle mCE={mce:.4f}")
    return result


# ---------------------------------------------------------------------------
# Evaluation Set D: DCM Accuracy
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_dcm_accuracy():
    log_progress("=== Eval Set D: DCM Accuracy ===")
    model = load_model('dccr_proposed')
    if model is None:
        return {}
    all_type_preds, all_type_trues = [], []
    all_sev_preds, all_sev_trues = [], []

    for c_idx, corr_type in enumerate(CORR_TYPES):
        for sev in range(1, 6):
            corr_dir = os.path.join(GTSRB_C_ROOT, corr_type, f'severity_{sev}')
            if not os.path.isdir(corr_dir):
                continue
            ds = GTSRBCDataset(GTSRB_C_ROOT, corr_type, sev, get_test_transform(64))
            if len(ds) == 0:
                continue
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
            for batch in loader:
                imgs = batch[0].to(DEVICE)
                out = model(imgs)
                _, type_logits, sev_raw, _ = out
                type_preds = type_logits.argmax(1).cpu().numpy()
                sev_pred_vals = (torch.sigmoid(sev_raw).squeeze(1) * 4.0
                                  + 1.0).cpu().numpy()  # scale to 1-5
                all_type_preds.extend(type_preds.tolist())
                all_type_trues.extend([c_idx] * len(type_preds))
                all_sev_preds.extend(sev_pred_vals.tolist())
                all_sev_trues.extend([sev] * len(type_preds))

    if not all_type_preds:
        return {}

    type_acc = float(np.mean(np.array(all_type_preds) == np.array(all_type_trues)))
    sev_mae_val = severity_mae(np.array(all_sev_preds), np.array(all_sev_trues))
    f1 = macro_f1(np.array(all_type_preds), np.array(all_type_trues), n_classes=16)

    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_type_trues, all_type_preds,
                           labels=list(range(16))).tolist()

    result = {
        'type_classification_acc': type_acc,
        'type_macro_f1': f1,
        'severity_mae': sev_mae_val,
        'confusion_matrix': cm,
    }
    out_path = os.path.join(RESULTS_RAW, 'dcm_accuracy.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    log_progress(f"  DCM: type_acc={type_acc:.4f} f1={f1:.4f} sev_mae={sev_mae_val:.4f}")
    return result


# ---------------------------------------------------------------------------
# Evaluation Set E: CURE-TSR
# ---------------------------------------------------------------------------
def eval_cure_tsr(model_names):
    log_progress("=== Eval Set E: CURE-TSR ===")
    cure_root = 'data/cure_tsr'
    synth_root = 'data/cure_tsr_synthetic'
    is_synthetic = os.path.exists(os.path.join(cure_root, 'IS_SYNTHETIC.txt'))
    actual_root = synth_root if (is_synthetic or not os.path.isdir(cure_root)
                                  or len(os.listdir(cure_root)) < 2) else cure_root

    if not os.path.isdir(actual_root):
        result = {'status': 'unavailable', 'note': 'CURE-TSR not available'}
        with open(os.path.join(RESULTS_RAW, 'cure_tsr_results.json'), 'w') as f:
            json.dump(result, f)
        return result

    ds = CURETSRDataset(actual_root, get_test_transform(64))
    if len(ds) == 0:
        result = {'status': 'unavailable', 'note': 'CURE-TSR dataset empty'}
        with open(os.path.join(RESULTS_RAW, 'cure_tsr_results.json'), 'w') as f:
            json.dump(result, f)
        return result

    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    results = {'is_synthetic': is_synthetic}
    for name in model_names:
        model = load_model(name)
        if model is None:
            continue
        logits, probs, labels = eval_model_on_loader(model, loader)
        valid = labels >= 0
        acc = float((logits[valid].argmax(1) == labels[valid]).mean()) if valid.sum() > 0 else 0.0
        results[name] = {'accuracy': acc}
        log_progress(f"  CURE-TSR {'*' if is_synthetic else ''} {name}: acc={acc:.4f}")

    with open(os.path.join(RESULTS_RAW, 'cure_tsr_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Evaluation Set F: BTSD
# ---------------------------------------------------------------------------
def eval_btsd(model_names):
    log_progress("=== Eval Set F: BTSD ===")
    btsd_root = 'data/btsd'
    mapping = os.path.join(btsd_root, 'class_mapping.json')
    if not os.path.exists(mapping):
        result = {'status': 'unavailable'}
        with open(os.path.join(RESULTS_RAW, 'btsd_results.json'), 'w') as f:
            json.dump(result, f)
        return result

    ds = BTSDDataset(btsd_root, mapping, split='test', transform=get_test_transform(64))
    if len(ds) == 0:
        result = {'status': 'unavailable', 'note': 'BTSD empty or no common classes'}
        with open(os.path.join(RESULTS_RAW, 'btsd_results.json'), 'w') as f:
            json.dump(result, f)
        return result

    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    results = {}
    for name in model_names:
        model = load_model(name)
        if model is None:
            continue
        logits, probs, labels = eval_model_on_loader(model, loader)
        acc = float((logits.argmax(1) == labels).mean())
        results[name] = {'accuracy': acc}
        log_progress(f"  BTSD {name}: acc={acc:.4f}")

    with open(os.path.join(RESULTS_RAW, 'btsd_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Evaluation Set G: MEMO
# ---------------------------------------------------------------------------
def eval_memo():
    log_progress("=== Eval Set G: MEMO (restricted) ===")
    from src.augmentations import memo_predict
    model = load_model('baseline_augmix')
    if model is None:
        return {}
    results = {}

    # Clean GTSRB
    ds = GTSRB(root=GTSRB_ROOT, split='test', download=False,
               transform=get_test_transform(64))
    correct = total = 0
    for i in range(min(500, len(ds))):  # Limit for speed
        img, label = ds[i]
        img = img.unsqueeze(0)
        # memo_predict requires gradients — do NOT wrap in torch.no_grad()
        logits = memo_predict(model, img, DEVICE, n_augmentations=16,
                              lr=1e-5, steps=1)
        pred = logits.argmax(1).item()
        correct += int(pred == label)
        total += 1
    clean_acc = correct / max(total, 1)
    results['clean_acc'] = clean_acc
    log_progress(f"  MEMO clean (sample): acc={clean_acc:.4f}")

    # GTSRB-C (5 types, sev 3 and 5, limited samples)
    rep_corruptions = ['gaussian_noise', 'fog', 'motion_blur', 'snow', 'jpeg_compression']
    memo_c_results = {}
    for corr_type in rep_corruptions:
        memo_c_results[corr_type] = {}
        for sev in [3, 5]:
            corr_dir = os.path.join(GTSRB_C_ROOT, corr_type, f'severity_{sev}')
            if not os.path.isdir(corr_dir):
                continue
            ds_c = GTSRBCDataset(GTSRB_C_ROOT, corr_type, sev, get_test_transform(64))
            if len(ds_c) == 0:
                continue
            correct = total = 0
            for i in range(min(200, len(ds_c))):
                img, label = ds_c[i]
                img = img.unsqueeze(0)
                # memo_predict requires gradients — do NOT wrap in torch.no_grad()
                logits = memo_predict(model, img, DEVICE, n_augmentations=16)
                pred = logits.argmax(1).item()
                correct += int(pred == label)
                total += 1
            acc = correct / max(total, 1)
            memo_c_results[corr_type][sev] = acc
            log_progress(f"  MEMO {corr_type} sev={sev}: acc={acc:.4f}")
    results['gtsrb_c_partial'] = memo_c_results
    results['note'] = 'MEMO evaluated on 500 clean + 200 per condition/severity subset'

    with open(os.path.join(RESULTS_RAW, 'memo_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Evaluation Set H: Calibration
# ---------------------------------------------------------------------------
def eval_calibration():
    log_progress("=== Eval Set H: Calibration ===")
    model_names = ['baseline_clean', 'baseline_augmix', 'dccr_no_dcl', 'dccr_proposed']
    loader = get_gtsrb_test_loader()
    results = {}

    for name in model_names:
        model = load_model(name)
        if model is None:
            continue
        logits, probs, labels = eval_model_on_loader(model, loader)
        rel_data = compute_reliability_data(probs, labels)
        results[name] = {'clean': rel_data}
        log_progress(f"  {name} clean ECE={rel_data['ece']:.4f}")

    with open(os.path.join(RESULTS_RAW, 'calibration_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Write honest note
    if 'dccr_proposed' in results and 'dccr_no_dcl' in results:
        ece_proposed = results['dccr_proposed']['clean']['ece']
        ece_no_dcl = results['dccr_no_dcl']['clean']['ece']
        improves = ece_proposed < ece_no_dcl
        note = (f"DCL {'improves' if improves else 'does NOT improve'} ECE. "
                f"dccr_proposed ECE={ece_proposed:.4f}, dccr_no_dcl ECE={ece_no_dcl:.4f}. "
                "Calibration improvement is EXPLORATORY, not a primary claimed contribution.")
        with open(os.path.join(RESULTS_RAW, 'calibration_note.txt'), 'w') as f:
            f.write(note)
        log_progress(f"  Calibration note: {note}")
    return results


# ---------------------------------------------------------------------------
# Evaluation Set I: Efficiency
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_efficiency():
    log_progress("=== Eval Set I: Efficiency ===")
    model_names = ['baseline_clean', 'baseline_augmix',
                   'se_resnet50_augmix', 'dccr_proposed']
    results = {}
    dummy = torch.randn(1, 3, 64, 64).to(DEVICE)

    for name in model_names:
        model = load_model(name)
        if model is None:
            continue
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        # Warm up
        for _ in range(10):
            model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        ms_per_img = (t1 - t0) * 10.0  # 100 passes / 1 img each = ms/img
        results[name] = {'params_M': n_params, 'inference_ms': ms_per_img}
        log_progress(f"  {name}: {n_params:.1f}M params, {ms_per_img:.2f}ms/img")

    with open(os.path.join(RESULTS_RAW, 'efficiency.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Master evaluation
# ---------------------------------------------------------------------------
def run_all_evaluations():
    ALL_MODELS = [
        'baseline_clean', 'baseline_augmix', 'baseline_augmax',
        'se_resnet50_augmix', 'dcm_only', 'dccr_proposed',
        'dccr_no_dcm', 'dccr_no_dcl',
        'dccr_stage2_only', 'dccr_stage3_only',
        'dccr_lambda_0.1', 'dccr_lambda_0.3', 'dccr_lambda_1.0',
    ]
    # Only evaluate models that exist
    existing = [n for n in ALL_MODELS
                if os.path.exists(os.path.join(MODELS_DIR, f'{n}.pth'))]
    log_progress(f"Found {len(existing)}/{len(ALL_MODELS)} trained models")

    main_models = [n for n in ['baseline_clean', 'baseline_augmix',
                                'se_resnet50_augmix', 'dccr_proposed',
                                'dcm_only'] if n in existing]

    clean_res = eval_clean(existing)
    gtsrb_c_res = eval_gtsrb_c(existing)
    oracle_res = eval_oracle()
    dcm_res = eval_dcm_accuracy()
    cure_res = eval_cure_tsr(main_models)
    btsd_res = eval_btsd(main_models)
    calib_res = eval_calibration()
    eff_res = eval_efficiency()
    # MEMO is slow — run last
    memo_res = eval_memo()

    # Write evaluation summary
    with open(os.path.join(LOGS_DIR, 'evaluation_summary.log'), 'w') as f:
        f.write("=== EVALUATION SUMMARY ===\n\n")
        f.write("Clean Accuracies:\n")
        for name, r in clean_res.items():
            f.write(f"  {name}: top1={r['top1']:.4f}\n")
        f.write("\nmCE Results:\n")
        for name, r in gtsrb_c_res.items():
            f.write(f"  {name}: mCE={r['mCE']:.4f}\n")

    ckpt = {
        'phase': 6, 'status': 'COMPLETE',
        'models_evaluated': len(existing),
        'outputs': [
            'clean_results.json', 'gtsrb_c_results.json',
            'oracle_results.json', 'dcm_accuracy.json',
            'cure_tsr_results.json', 'btsd_results.json',
            'calibration_results.json', 'efficiency.json', 'memo_results.json'
        ]
    }
    with open('checkpoints/phase6.json', 'w') as f:
        json.dump(ckpt, f, indent=2)
    log_progress("=== Phase 6 complete ===")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=str, default='all')
    args = parser.parse_args()
    if args.run == 'all':
        run_all_evaluations()
    else:
        # Run individual evaluation
        if args.run == 'clean':
            eval_clean(['baseline_clean', 'baseline_augmix', 'dccr_proposed'])
        elif args.run == 'gtsrb_c':
            eval_gtsrb_c(['baseline_clean', 'baseline_augmix', 'dccr_proposed'])
        elif args.run == 'oracle':
            eval_oracle()
        elif args.run == 'dcm':
            eval_dcm_accuracy()
        elif args.run == 'efficiency':
            eval_efficiency()
