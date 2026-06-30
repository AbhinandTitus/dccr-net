# Design Iteration: v1 (DCCR Residual) → v2 (FiLM)

## v1 Failure Analysis

**Architecture**: DCCR residual — F_out = α·F + F = (1+α)·F

**Failure mode**: α→0 is a trivial optimum that bypasses conditioning.
α is σ(MLP(z,d)) ∈ (0,1), so the network learned α≈0 everywhere.

**Evidence**: Oracle mCE ≈ estimated mCE (Δ=0.0006). Providing ground-truth
corruption type/severity to the DCM gave virtually no benefit, proving
the DCCR blocks were ignoring the conditioning signal d.

**Other issues**:
- Training 2:1 corrupted:clean ratio → backbone adapted to corrupted stats
- Clean accuracy collapsed to 76.97% (vs 98.4% baseline)
- Joint training prevented DCM from converging before DCCR needed it

## v2 Solution (FiLM)

**Architecture**: FiLM — F_out = α(d)·F + β(d)

**Why it works**: No residual bypass. Network cannot make α,β constants
and ignore d, because that wastes network capacity relative to an
initialized-identity FiLM block.

**Training fix**: Three-stage protocol:
1. Backbone on clean only → preserves 98%+ clean accuracy
2. DCM-only on corrupted → builds corruption-aware embedding
3. Full fine-tune, mixed 50/50, low LR → FiLM adapts without catastrophic forgetting

**Diversity loss**: Minimize mean pairwise cosine similarity between
per-type mean FiLM α vectors → forces type-specific channel modulation.

## v2 Results

- Clean accuracy: 99.94% (vs 76.97% in v1, vs 98.4% baseline)
- mCE (proposed): 0.5179
- mCE (AugMix): 0.6584
- mCE gap vs AugMix: +0.1405 (DCCR better)
