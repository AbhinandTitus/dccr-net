# Supplementary Technical Notes

## Degradation Embedding Design

### Why NOT outer product
An outer product `t ⊗ s_onehot` produces a 16×5=80 dimensional tensor that implies multiplicative independence between type and severity distributions. This is mathematically stronger than what the DCM architecture justifies. We use concatenation instead.

### Corrected Embedding Formula

```
t = softmax(type_logits)           ∈ ℝ¹⁶
s_raw ∈ ℝ¹                         (raw severity estimate)
s = sigmoid(s_raw) × 4             ∈ [0, 4]
s_soft[k] = softmax(-|k - s| × 10) ∈ ℝ⁵  (soft one-hot)
combined = [t; s_soft]             ∈ ℝ²¹
d = ReLU(W_embed × combined + b)   ∈ ℝ³²
```

The soft one-hot uses temperature=10 to be approximately hard at test time while remaining differentiable during training.

## DCL Loss Formulation

```
p_k  = softmax(f(x_k))    (recognition output at severity k)
p_k1 = softmax(f(x_{k+1}))(recognition output at severity k+1)
m    = (p_k + p_{k+1}) / 2
L_DCL = 0.5 × KL(p_k || m) + 0.5 × KL(p_{k+1} || m)
```

Both p_k and p_{k+1} are differentiable (not detached).
This encourages consistent predictions across adjacent severities.

## FiLM Conditioning (Fix v2)

The original DCCR block used a residual formulation:

```
F_out = α ⊙ F + F  = (1 + α) ⊙ F    [DCCR v1 — FAILED]
```

Setting α→0 is a trivial optimum that bypasses conditioning entirely. Oracle mCE ≈ estimated mCE (Δ=0.0006) confirmed this failure mode.

The FiLM (Feature-wise Linear Modulation) replacement:

```
F_out = α(d) ⊙ F + β(d)    [FiLM — no bypass possible]
α = Linear(ReLU(Linear(ReLU(Linear([gap(F); d]))))) ∈ ℝᶜ
β = Linear(same trunk)                               ∈ ℝᶜ
```

Initialization: α_head.bias=1, β_head.bias=0 → identity at epoch 0.
This allows gradual learning without catastrophic disruption of pretrained features.

## FiLM Diversity Loss

To prevent type-agnostic FiLM collapse (all corruption types mapped to same α):

```
μ_t = E[α | type=t]            per-type mean alpha ∈ ℝᶜ
μ̂_t = μ_t / ||μ_t||₂          normalize to unit sphere
L_div = mean_{i<j} <μ̂_i, μ̂_j>  minimize mean cosine similarity
```

Using cosine similarity (bounded in [-1,1]) instead of L2 distance (unbounded) prevents NaN loss during Stage 2 training.

## Three-Stage Training Protocol

- **Stage 1 (20 epochs, lr=1e-4)**: ResNet50 backbone on clean GTSRB only. All params trainable. Standard CE loss. Achieves >98.7% val accuracy.
- **Stage 2 (15 epochs, lr=5e-4)**: Freeze backbone+FiLM. Train DCM only. Loss: λ_deg×L_deg + λ_sev×L_sev. DCM learns corruption-type/severity estimation without destabilizing FiLM blocks or backbone features.
- **Stage 3 (10 epochs, lr=1e-5)**: Unfreeze all. Mixed data (50% clean + 50% corrupted). Full loss: L_rec + λ_deg×L_deg + λ_sev×L_sev + λ_dcl×L_DCL + λ_div×L_div. Recognition loss anchors FiLM to preserve backbone accuracy.

Key insight: training FiLM without L_rec in Stage 2 caused α→±∞ divergence (NaN loss). The diversity loss is only applied in Stage 3 where L_rec prevents feature destruction.

## Hyperparameter Table

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Stage 1 LR | 1e-4, CosineAnnealingLR (20 epochs) |
| Stage 2 LR | 5e-4, CosineAnnealingLR (15 epochs) |
| Stage 3 LR | 1e-5, CosineAnnealingLR (10 epochs) |
| Weight decay | 1e-4 |
| Batch size | 64 (RTX 3060 Laptop, 6GB VRAM) |
| Mixed precision | AMP (GradScaler) |
| λ_deg | 0.5 (Stage 2), 0.3 (Stage 3) |
| λ_sev | 0.2 (Stage 2), 0.1 (Stage 3) |
| λ_dcl | 0.5 (Stage 3 only) |
| λ_div | 0.1 (Stage 3 only) |
| AugMix λ_JSD | 12.0 |
| Input size | 64×64 |
| Normalization | ImageNet mean/std |
| Random seed | 42 |

## Dataset Protocol Paragraph (for Methods section)

*To be adapted in the paper:*

> We strictly separate the use of GTSRB data into two non-overlapping pipelines. For evaluation, we generate GTSRB-C by applying 15 corruption types at 5 severity levels to the official GTSRB test split (12,630 images), following Hendrycks & Dietterich~\cite{hendrycks2019benchmarking}. For training the DCM auxiliary head, we generate a separate corrupted training set from the GTSRB training split. No GTSRB-C test images are seen during training, preventing any form of evaluation leakage.
