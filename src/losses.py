"""
Loss functions for DCCR-Net Fix Run (FiLM v2).
Key addition: film_diversity_loss forces type-specific FiLM modulation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


def js_divergence(p: torch.Tensor, q: torch.Tensor,
                  eps: float = 1e-8) -> torch.Tensor:
    """Symmetric JS divergence. Shape: (B, C) → (B,)."""
    m = 0.5 * (p + q)
    kl_pm = (p * (p.clamp(eps).log() - m.clamp(eps).log())).sum(dim=1)
    kl_qm = (q * (q.clamp(eps).log() - m.clamp(eps).log())).sum(dim=1)
    return 0.5 * kl_pm + 0.5 * kl_qm


def film_diversity_loss(alphas: List[torch.Tensor],
                        type_labels: torch.Tensor) -> torch.Tensor:
    """
    Penalizes identical FiLM alpha vectors across different corruption types.
    Maximizes pairwise cosine similarity differences between per-type mean
    alpha vectors. Uses normalized distances so the loss is bounded in [-1, 0].

    alphas: list of (B, C) tensors — one per FiLM block.
    type_labels: (B,) integer corruption type labels 0-15.
    Returns scalar in [-1, 0] (lower = more diverse = better).
    """
    block_losses = []

    for alpha in alphas:
        # Compute per-type mean alpha
        type_means = []
        for t in range(16):
            mask = (type_labels == t)
            if mask.sum() < 2:
                continue
            type_means.append(alpha[mask].mean(dim=0))  # (C,)

        if len(type_means) < 2:
            continue

        stacked = torch.stack(type_means, dim=0)  # (T, C)
        # Normalize each row to unit sphere — cosine similarity space
        stacked_norm = F.normalize(stacked, p=2, dim=1)  # (T, C)
        # Pairwise cosine similarities: sim[i,j] = <stacked_norm[i], stacked_norm[j]>
        # We want to MINIMIZE similarity (maximize diversity)
        # Mean pairwise similarity → minimize it. Bounded in [-1, 1].
        T = stacked_norm.shape[0]
        sims = []
        for i in range(T):
            for j in range(i + 1, T):
                sims.append((stacked_norm[i] * stacked_norm[j]).sum())
        if sims:
            mean_sim = torch.stack(sims).mean()
            block_losses.append(mean_sim)   # minimize mean cosine similarity

    if block_losses:
        return torch.stack(block_losses).mean()
    # Return 0 with grad path to alphas[0] so backward() doesn't fail
    return (alphas[0] * 0).mean()


class DCCRLoss(nn.Module):
    """
    Combined loss for three-stage FiLM training.
    Supports stage-specific lambda sets.
    """
    def __init__(self, lambda_deg: float = 0.3, lambda_sev: float = 0.1,
                 lambda_dcl: float = 0.5, lambda_div: float = 0.1):
        super().__init__()
        self.lambda_deg = lambda_deg
        self.lambda_sev = lambda_sev
        self.lambda_dcl = lambda_dcl
        self.lambda_div = lambda_div
        self.huber = nn.HuberLoss(reduction='mean', delta=1.0)

    def forward(self, logits, type_logits, sev_raw,
                labels, deg_type_labels, sev_labels,
                logits_k=None, logits_k1=None,
                alphas=None):

        # Recognition loss (zero'd if logits detached or None)
        l_rec = F.cross_entropy(logits, labels) if logits is not None else \
                torch.tensor(0.0, device=deg_type_labels.device)

        # Degradation type classification
        if type_logits is not None and self.lambda_deg > 0:
            l_deg = F.cross_entropy(type_logits, deg_type_labels)
        else:
            l_deg = torch.tensor(0.0, device=l_rec.device)

        # Severity regression
        if sev_raw is not None and self.lambda_sev > 0:
            sev_pred = torch.sigmoid(sev_raw).squeeze(1)  # [0,1]
            l_sev = self.huber(sev_pred, sev_labels.float())
        else:
            l_sev = torch.tensor(0.0, device=l_rec.device)

        # DCL: JS divergence between adjacent severity predictions
        if logits_k is not None and logits_k1 is not None and self.lambda_dcl > 0:
            l_dcl = js_divergence(
                F.softmax(logits_k, dim=1),
                F.softmax(logits_k1, dim=1)
            ).mean()
        else:
            l_dcl = torch.tensor(0.0, device=l_rec.device)

        # FiLM diversity loss
        if alphas is not None and len(alphas) > 0 and self.lambda_div > 0:
            l_div = film_diversity_loss(alphas, deg_type_labels)
        else:
            l_div = torch.tensor(0.0, device=l_rec.device)

        total = (l_rec
                 + self.lambda_deg * l_deg
                 + self.lambda_sev * l_sev
                 + self.lambda_dcl * l_dcl
                 + self.lambda_div * l_div)

        return total, {
            'l_rec': l_rec.item(),
            'l_deg': l_deg.item(),
            'l_sev': l_sev.item(),
            'l_dcl': l_dcl.item(),
            'l_div': l_div.item(),
            'total': total.item(),
        }
