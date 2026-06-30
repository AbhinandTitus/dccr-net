"""
Metrics: mCE, ECE, accuracy utilities for DCCR-Net project.
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional


CORRUPTION_TYPES = [
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
    'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
    'brightness', 'contrast', 'elastic_transform', 'pixelate',
    'jpeg_compression'
]
CORRUPTION_ABBREV = [
    'G.Noise', 'S.Noise', 'I.Noise', 'D.Blur',
    'Gl.Blur', 'M.Blur', 'Z.Blur', 'Snow', 'Frost', 'Fog',
    'Bright', 'Contrast', 'Elastic', 'Pixelate',
    'JPEG'
]
NUM_CORRUPTIONS = 15  # index 0-14; index 15 = clean
SEVERITY_LEVELS = [1, 2, 3, 4, 5]


def top1_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def top5_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    top5 = logits.topk(5, dim=1).indices
    correct = top5.eq(targets.unsqueeze(1).expand_as(top5))
    return correct.any(dim=1).float().mean().item()


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error with equal-width bins."""
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_reliability_data(probs: np.ndarray, labels: np.ndarray,
                              n_bins: int = 15) -> Dict:
    """Returns bin accuracies, confidences, and counts for reliability diagrams."""
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs, bin_confs, bin_counts = [], [], []
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        bin_counts.append(int(mask.sum()))
        if mask.sum() == 0:
            bin_accs.append(0.0)
            bin_confs.append((lo + hi) / 2)
        else:
            bin_accs.append(float(correct[mask].mean()))
            bin_confs.append(float(confidences[mask].mean()))
    return {
        'bin_accs': bin_accs,
        'bin_confs': bin_confs,
        'bin_counts': bin_counts,
        'bin_boundaries': list(bin_boundaries),
        'ece': compute_ece(probs, labels, n_bins)
    }


def compute_mce(
    model_accs: Dict[str, Dict[str, float]],   # {corr_type: {sev: acc}}
    baseline_accs: Dict[str, Dict[str, float]],
    severity_levels: List[int] = SEVERITY_LEVELS
) -> Tuple[float, Dict[str, float]]:
    """
    Compute mCE for a model relative to baseline_clean.
    model_accs[corr_type][severity] = accuracy
    Returns (mCE_scalar, {corr_type: CE})
    """
    ce_per_corruption = {}
    for c in CORRUPTION_TYPES:
        model_err = np.mean([1.0 - model_accs.get(c, {}).get(s, 0.0)
                             for s in severity_levels])
        base_err = np.mean([1.0 - baseline_accs.get(c, {}).get(s, 0.0)
                            for s in severity_levels])
        if base_err < 1e-6:
            ce_per_corruption[c] = 1.0
        else:
            ce_per_corruption[c] = model_err / base_err
    mce = float(np.mean(list(ce_per_corruption.values())))
    return mce, ce_per_corruption


def severity_mae(pred_sevs: np.ndarray, true_sevs: np.ndarray) -> float:
    return float(np.mean(np.abs(pred_sevs - true_sevs)))


def macro_f1(preds: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(labels, preds, average='macro',
                          labels=list(range(n_classes)), zero_division=0))
