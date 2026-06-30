"""
Rebuild gtsrb_c_results.json and clean_results.json from v3_full_results.json.
Maps new v4 model names to the legacy names expected by visualize.py.
Run after eval_v3.py (and optionally eval_no_film_fix.py) completes.
"""
import json, os, numpy as np

CORRUPTION_TYPES = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur',
    'motion_blur','zoom_blur','snow','frost','fog','brightness','contrast',
    'elastic_transform','pixelate','jpeg_compression'
]
SEVERITIES = [1, 2, 3, 4, 5]

# New eval name → legacy visualize.py name
NAME_MAP = {
    'baseline_clean':       'baseline_clean',
    'baseline_augmix':      'baseline_augmix',
    'se_resnet50_augmix':   'se_resnet50_augmix',
    'dccr_final_proposed':  'dccr_proposed',
    'dccr_no_dcm_ablation': 'dccr_no_dcm',
    'dccr_no_film_fix':     'dccr_no_dcl',
    'dccr_stage2_only':     'dccr_stage2_only',
    'dccr_stage3_only':     'dccr_stage3_only',
}

with open('results/raw/v3_full_results.json') as f:
    full = json.load(f)

mCE_data = full.get('mCE', {})
clean_data = full.get('clean_accuracy', {})
per_type_sev = full.get('gtsrb_c_per_type_sev', {})
ece_data = full.get('ece', {})
sev_curves = full.get('sev_curves', {})

# baseline_clean CE denominators (for worst_case_acc computation we use raw accs)
baseline_name_in_full = 'baseline_clean'

# Build gtsrb_c_results.json
gtsrb_c = {}
for new_name, leg_name in NAME_MAP.items():
    mce = mCE_data.get(new_name)
    accs_raw = per_type_sev.get(new_name, {})
    if not accs_raw:
        # Still useful to include mCE even without per-type data
        gtsrb_c[leg_name] = {
            'mCE': float(mce) if mce is not None else float('nan'),
            'worst_case_acc': float('nan'),
            'accs': {}
        }
        continue

    accs = {}
    worst = 1.0
    for ct in CORRUPTION_TYPES:
        ct_data = accs_raw.get(ct, {})
        accs[ct] = {}
        for sv in SEVERITIES:
            v = ct_data.get(str(sv), ct_data.get(sv))
            if v is not None:
                accs[ct][str(sv)] = float(v)
                if float(v) < worst:
                    worst = float(v)
    gtsrb_c[leg_name] = {
        'mCE': float(mce) if mce is not None else float('nan'),
        'worst_case_acc': worst,
        'accs': accs
    }

os.makedirs('results/raw', exist_ok=True)
with open('results/raw/gtsrb_c_results.json', 'w') as f:
    json.dump(gtsrb_c, f, indent=2)
print("Saved: results/raw/gtsrb_c_results.json")

# Build clean_results.json
clean = {}
for new_name, leg_name in NAME_MAP.items():
    acc = clean_data.get(new_name)
    if acc is not None:
        clean[leg_name] = {'top1': float(acc)}
with open('results/raw/clean_results.json', 'w') as f:
    json.dump(clean, f, indent=2)
print("Saved: results/raw/clean_results.json")

# Build oracle_results.json (for visualize.py)
oracle_mce = full.get('oracle_mCE')
est_mce = full.get('estimated_mCE')
oracle_gap = full.get('oracle_gap')
oracle_res = {
    'mCE': float(oracle_mce) if oracle_mce is not None else float('nan'),
    'estimated_mCE': float(est_mce) if est_mce is not None else float('nan'),
    'gap': float(oracle_gap) if oracle_gap is not None else float('nan'),
}
with open('results/raw/oracle_results.json', 'w') as f:
    json.dump(oracle_res, f, indent=2)
print("Saved: results/raw/oracle_results.json")

# Build calibration_results.json from ECE data
calib = {}
for new_name, leg_name in NAME_MAP.items():
    ece = ece_data.get(new_name)
    if ece is not None:
        calib[leg_name] = {'ece': float(ece)}
with open('results/raw/calibration_results.json', 'w') as f:
    json.dump(calib, f, indent=2)
print("Saved: results/raw/calibration_results.json")

# Build dcm_accuracy.json
dcm_per_type = full.get('dcm_per_type', {})
overall_dcm = full.get('dcm_type_acc')
if dcm_per_type and overall_dcm is not None:
    dcm_out = {
        'type_classification_acc': float(overall_dcm),
        'overall': float(overall_dcm),
        'per_type': {ct: float(v) for ct, v in dcm_per_type.items()}
    }
    with open('results/raw/dcm_accuracy.json', 'w') as f:
        json.dump(dcm_out, f, indent=2)
    print("Saved: results/raw/dcm_accuracy.json")

# Build memo_results.json
memo_data = full.get('memo', {})
if memo_data:
    with open('results/raw/memo_results.json', 'w') as f:
        json.dump(memo_data, f, indent=2)
    print("Saved: results/raw/memo_results.json")

# Build cure_tsr_results.json
cure_data = full.get('cure_tsr', {})
if cure_data:
    cure_out = {}
    for new_name, leg_name in NAME_MAP.items():
        acc = cure_data.get(new_name)
        if acc is not None:
            cure_out[leg_name] = {'accuracy': float(acc)}
    with open('results/raw/cure_tsr_results.json', 'w') as f:
        json.dump(cure_out, f, indent=2)
    print("Saved: results/raw/cure_tsr_results.json")

# Print summary
print("\n=== REBUILT RESULTS SUMMARY ===")
print(f"{'Model':<30} {'Clean':>7} {'mCE':>7} {'ECE':>7} {'WorstAcc':>10}")
print("-" * 60)
for new_name, leg_name in NAME_MAP.items():
    c = clean_data.get(new_name, float('nan'))
    m = mCE_data.get(new_name, float('nan'))
    e = ece_data.get(new_name, float('nan'))
    w = gtsrb_c.get(leg_name, {}).get('worst_case_acc', float('nan'))
    c_s = f"{c:.4f}" if not (isinstance(c, float) and np.isnan(c)) and c is not None else "N/A"
    m_s = f"{m:.4f}" if not (isinstance(m, float) and np.isnan(m)) and m is not None else "N/A"
    e_s = f"{e:.4f}" if not (isinstance(e, float) and np.isnan(e)) and e is not None else "N/A"
    w_s = f"{w:.4f}" if not (isinstance(w, float) and np.isnan(w)) else "N/A"
    print(f"  {leg_name:<28} {c_s:>7} {m_s:>7} {e_s:>7} {w_s:>10}")
print()
# Key gap
aug = mCE_data.get('baseline_augmix')
prop = mCE_data.get('dccr_final_proposed')
if aug and prop:
    print(f"  mCE gap (AugMix - Proposed): {aug - prop:+.4f}")
    print(f"  Oracle mCE: {oracle_mce:.4f}" if oracle_mce else "  Oracle mCE: N/A")
print()
print("Done. Ready for: venv/bin/python3 src/visualize.py --run all")
