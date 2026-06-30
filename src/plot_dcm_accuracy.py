"""
Plot DCM per-type accuracy bar chart for dccr_final_proposed.

Reads results/raw/v3_full_results.json (produced by eval_v3.py section D)
and writes paper_package/figures/dcm_accuracy.png.

Usage:
    python src/plot_dcm_accuracy.py
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, os

with open('results/raw/v3_full_results.json') as f:
    res = json.load(f)

dcm_per = res.get('dcm_per_type', {})
if not dcm_per:
    print("No DCM per-type data")
    exit()

TYPES = list(dcm_per.keys())
ACCS  = [dcm_per[t] for t in TYPES]
RANDOM_BASELINE = 1/15

fig, ax = plt.subplots(figsize=(10, 4))
colors = ['#2196F3' if a > RANDOM_BASELINE * 1.5 else '#FF9800'
          if a > RANDOM_BASELINE else '#F44336' for a in ACCS]
bars = ax.bar(range(len(TYPES)), ACCS, color=colors, width=0.7, edgecolor='white')
ax.axhline(RANDOM_BASELINE, color='red', linestyle='--', linewidth=1.5,
           label=f'Random baseline (1/15 = {RANDOM_BASELINE:.3f})')
ax.set_xticks(range(len(TYPES)))
ax.set_xticklabels([t.replace('_',' ') for t in TYPES],
                    rotation=45, ha='right', fontsize=8)
ax.set_ylabel('Classification Accuracy', fontsize=10)
ax.set_title('DCM Corruption Type Classification Accuracy per Category', fontsize=11)
ax.set_ylim(0, 1.0)
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)
overall = np.mean(ACCS)
ax.text(0.98, 0.95, f'Overall: {overall:.3f}', transform=ax.transAxes,
        ha='right', va='top', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.tight_layout()
os.makedirs('results/figures', exist_ok=True)
plt.savefig('results/figures/dcm_type_accuracy.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: results/figures/dcm_type_accuracy.png")
