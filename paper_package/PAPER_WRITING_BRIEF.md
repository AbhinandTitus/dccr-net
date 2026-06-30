# DCCR-Net Paper Writing Brief

## What the Results Actually Show

- The mCE gap vs AugMix is 0.1405 (**strong** result)
- Oracle mCE gap vs AugMix: -0.0779 (weak oracle signal)
- DCM corruption type accuracy: 0.9103
- DCM severity MAE: 0.0000

## Figure-to-Claim Mapping

| Figure | Claim Supported |
|--------|----------------|
| Fig1 (motivation.png) | Baseline methods degrade under corruption; DCCR maintains accuracy |
| Fig2 (architecture.png) | DCCR-Net architecture overview |
| Fig3 (channel_activations.png) | DCCR adapts channel emphasis based on corruption type |
| Fig4 (tsne.png) | DCCR features are more consistent across corruption severities |
| Fig5 (per_corruption.png) | DCCR improves across most corruption types |
| Fig6 (severity_curves.png) | DCCR degradation slope is gentler |
| Fig7 (dcm_confusion.png) | DCM can classify corruption types |
| Fig8 (reliability_diagrams.png) | Calibration (EXPLORATORY — may not improve) |
| Fig9 (failure_cases.png) | Qualitative failure analysis |
| Fig10 (film_heatmap.png) | FiLM α heatmap: type-specific channel modulation |

## Table-to-Section Mapping

| Table | Section |
|-------|--------|
| Table 1 (main results) | Section IV: Experiments — Main Comparison |
| Table 2 (ablation) | Section IV: Ablation Study |
| Table 3 (per-corruption) | Section IV: Per-Corruption Analysis |
| Table 4 (calibration) | Section IV: Calibration (Exploratory) |
| Table 5 (lambda sensitivity) | Section IV: Hyperparameter Sensitivity |
| Table 6 (efficiency) | Section IV: Computational Cost |

## Honest Assessment

- **GO**: mCE gap is large enough for a strong paper claim.

### Calibration Note
DCL does NOT improve ECE. Do NOT claim calibration improvement. The reliability diagrams show this honestly.

## Recommended Novelty Framing

1. **Primary**: Degradation-conditioned channel recalibration via estimated corruption type/severity
2. **Secondary**: DCM provides interpretable corruption type classification (Fig 7)
3. **Supporting**: Oracle study quantifies the upper bound of conditioning benefits
4. **Honest limitation**: CURE-TSR substitute used (institutional access issue), BTSD offline

## Required Citations

- AugMix (Hendrycks et al., 2020)
- AugMax (Wang et al., 2021)
- SE-Net (Hu et al., 2018)
- CBAM (Woo et al., 2018)
- FiLM (Perez et al., 2018)
- Conditional Channel Gated Networks (Bejnordi et al., 2019)
- TTT++ (Liu et al., 2021)
- MEMO (Zhang et al., 2022)
- TENT (Wang et al., 2021)
- CURE-TSR (Temel et al., 2017)
- ImageNet-C / GTSRB-C style (Hendrycks & Dietterich, 2019)
- GTSRB (Stallkamp et al., 2012)
- BTSD (Timofte et al., 2009)
