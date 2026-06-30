"""
Full GTSRB-C evaluation pipeline (v4 / corrected fog+glass_blur data).

Sections
--------
A  Clean GTSRB accuracy for all models
B  GTSRB-C mCE (15 corruption types × 5 severities) for all models
C  Oracle evaluation — feeds ground-truth corruption labels to FiLM
D  DCM per-type accuracy breakdown
E  MEMO test-time adaptation on baseline_augmix
F  Per-severity accuracy curves (used for visualize.py plots)
G  ECE calibration on clean GTSRB test set
H  CURE-TSR / synthetic robustness checks

Results are written to results/raw/v3_full_results.json and then legacy
result files are rebuilt via rebuild_result_files.py.

Usage:
    python src/eval_v3.py
"""
import torch, torch.nn.functional as F
import numpy as np, pandas as pd, json, os, sys, glob
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import GTSRB
from PIL import Image
sys.path.insert(0, '.')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GTSRB_C_DIR = 'data/gtsrb_c'
torch.manual_seed(42)

# -- Corruption types (must match generation order) --------------------------
CORRUPTION_TYPES = [
    'gaussian_noise','shot_noise','impulse_noise',
    'defocus_blur','glass_blur','motion_blur','zoom_blur',
    'snow','frost','fog','brightness','contrast',
    'elastic_transform','pixelate','jpeg_compression'
]
SEVERITIES = [1, 2, 3, 4, 5]

# -- Load all models ---------------------------------------------------------
from src.models import (DCCRResNet50, DCCRResNet50_NoDCM, DCCRResNet50_NoDCCR,
                        ResNet50Baseline, SEResNet50)

def load_model(cls, path, device, strict=True):
    m = cls(pretrained=False)
    ckpt = torch.load(path, map_location='cpu')
    state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
    missing, unexpected = m.load_state_dict(state, strict=False)
    if strict and missing:
        raise RuntimeError(f"Missing key(s) in state_dict: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected key(s) in state_dict: {unexpected}")
    return m.to(device).eval()

MODELS = {
    'baseline_clean':       ('ResNet50Baseline', 'trained_models/baseline_clean.pth'),
    'baseline_augmix':      ('ResNet50Baseline', 'trained_models/baseline_augmix.pth'),
    'se_resnet50_augmix':   ('SEResNet50',        'trained_models/se_resnet50_augmix.pth'),
    'dccr_final_proposed':  ('DCCRResNet50',      'trained_models/dccr_final_proposed.pth'),
    'dccr_no_dcm_ablation': ('DCCRResNet50',      'trained_models/dccr_no_dcm_ablation.pth'),
    'dccr_no_film_fix':     ('DCCRResNet50',      'trained_models/dccr_final_proposed.pth'),
    'dccr_stage2_only':     ('DCCRResNet50',      'trained_models/dccr_stage2_only.pth',  False),
    'dccr_stage3_only':     ('DCCRResNet50',      'trained_models/dccr_stage3_only.pth',  False),
}

CLASS_MAP = {
    'ResNet50Baseline':   ResNet50Baseline,
    'SEResNet50':         SEResNet50,
    'DCCRResNet50':       DCCRResNet50,
    'DCCRResNet50_NoDCM': DCCRResNet50_NoDCM,
}

loaded = {}
for name, entry in MODELS.items():
    cls_name, path = entry[0], entry[1]
    strict = entry[2] if len(entry) > 2 else True
    if os.path.exists(path):
        loaded[name] = load_model(CLASS_MAP[cls_name], path, DEVICE, strict=strict)
        print(f"  Loaded: {name}")
    else:
        print(f"  MISSING: {name} at {path}")

# -- Transforms --------------------------------------------------------------
TF = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -- Load GTSRB-C index ------------------------------------------------------
IDX_PATH = os.path.join(GTSRB_C_DIR, 'index.json')
with open(IDX_PATH) as f:
    gtsrb_c_index = json.load(f)

# -- Helper: evaluate accuracy -----------------------------------------------
def eval_accuracy(model, image_paths_labels, batch_size=256,
                  oracle_type=None, oracle_sev=None):
    correct = total = 0
    for i in range(0, len(image_paths_labels), batch_size):
        batch = image_paths_labels[i:i+batch_size]
        imgs, labels = [], []
        otypes, osevs = [], []
        for j, (path, lbl) in enumerate(batch):
            try:
                img = TF(Image.open(path).convert('RGB'))
            except:
                img = torch.zeros(3, 64, 64)
            imgs.append(img)
            labels.append(lbl)
            if oracle_type is not None:
                otypes.append(oracle_type[i+j])
                osevs.append(oracle_sev[i+j])

        x = torch.stack(imgs).to(DEVICE)
        y = torch.tensor(labels).to(DEVICE)

        with torch.no_grad(), torch.cuda.amp.autocast():
            if oracle_type is not None:
                ot = torch.tensor(otypes).to(DEVICE)
                os_ = torch.tensor(osevs, dtype=torch.float32).to(DEVICE)
                out = model(x, oracle_deg_type=ot, oracle_sev=os_)
            else:
                out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return correct / max(total, 1)

# -- A. Clean GTSRB accuracy -------------------------------------------------
print("\n=== A. CLEAN GTSRB ACCURACY ===")
clean_ds = GTSRB('data/gtsrb', split='test', transform=TF)
clean_ld = DataLoader(clean_ds, batch_size=256, shuffle=False,
                      num_workers=4, pin_memory=True)

clean_results = {}
for name, model in loaded.items():
    correct = total = 0
    with torch.no_grad():
        for x, y in clean_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.cuda.amp.autocast():
                out = model(x)
                logits = out[0] if isinstance(out, (tuple,list)) else out
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    acc = correct / total
    clean_results[name] = acc
    print(f"  {name:<30s}: {acc:.4f}")

# -- B. GTSRB-C mCE ----------------------------------------------------------
print("\n=== B. GTSRB-C mCE EVALUATION ===")
print("  This may take 60-90 minutes. Progress shown per corruption type.")

from collections import defaultdict
index_lookup = defaultdict(lambda: defaultdict(list))
for entry in gtsrb_c_index:
    ct = entry['corruption_type']
    sv = entry['severity']
    index_lookup[ct][sv].append((entry['path'], entry['label']))

gtsrb_c_results = {name: {} for name in loaded}

for ct in CORRUPTION_TYPES:
    print(f"  Processing: {ct}")
    for sv in SEVERITIES:
        items = index_lookup[ct][sv]
        if not items:
            print(f"    WARNING: No images for {ct} sev={sv}")
            continue
        for name, model in loaded.items():
            acc = eval_accuracy(model, items)
            if ct not in gtsrb_c_results[name]:
                gtsrb_c_results[name][ct] = {}
            gtsrb_c_results[name][ct][sv] = acc

def compute_mCE(results, baseline_name='baseline_clean'):
    baseline = results[baseline_name]
    mCE_per_model = {}
    for name, model_res in results.items():
        CE_per_type = []
        for ct in CORRUPTION_TYPES:
            if ct not in model_res or ct not in baseline:
                continue
            model_errs    = np.mean([1 - model_res[ct].get(sv,0)
                                     for sv in SEVERITIES])
            baseline_errs = np.mean([1 - baseline[ct].get(sv,0)
                                     for sv in SEVERITIES])
            if baseline_errs > 0:
                CE_per_type.append(model_errs / baseline_errs)
        mCE_per_model[name] = np.mean(CE_per_type) if CE_per_type else None
    return mCE_per_model

mCE = compute_mCE(gtsrb_c_results)
print("\n  mCE results:")
for name, val in mCE.items():
    gap = (mCE.get('baseline_augmix', 1.0) or 1.0) - (val or 1.0)
    print(f"  {name:<30s}: mCE={val:.4f}  gap_vs_augmix={gap:+.4f}")

# -- C. Oracle evaluation (DCCRResNet50 only) --------------------------------
print("\n=== C. ORACLE EVALUATION ===")
oracle_results = {}
oracle_mCE = None
est_mCE = None
aug_mCE = None
if 'dccr_final_proposed' in loaded:
    oracle_model = loaded['dccr_final_proposed']
    for ct in CORRUPTION_TYPES:
        ct_idx = CORRUPTION_TYPES.index(ct)
        oracle_results[ct] = {}
        for sv in SEVERITIES:
            items = index_lookup[ct][sv]
            if not items:
                continue
            n = len(items)
            o_types = [ct_idx] * n
            o_sevs  = [float(sv)] * n
            acc = eval_accuracy(oracle_model, items,
                                oracle_type=o_types, oracle_sev=o_sevs)
            oracle_results[ct][sv] = acc

    oracle_mCE_vals = []
    baseline = gtsrb_c_results.get('baseline_clean', {})
    for ct in CORRUPTION_TYPES:
        if ct not in oracle_results or ct not in baseline:
            continue
        m_err = np.mean([1 - oracle_results[ct].get(sv,0) for sv in SEVERITIES])
        b_err = np.mean([1 - baseline[ct].get(sv,0) for sv in SEVERITIES])
        if b_err > 0:
            oracle_mCE_vals.append(m_err / b_err)
    oracle_mCE = np.mean(oracle_mCE_vals) if oracle_mCE_vals else None
    est_mCE    = mCE.get('dccr_final_proposed')
    aug_mCE    = mCE.get('baseline_augmix')
    print(f"  Oracle mCE:    {oracle_mCE:.4f}")
    print(f"  Estimated mCE: {est_mCE:.4f}")
    print(f"  Oracle gap (oracle - estimated): {(oracle_mCE or 0)-(est_mCE or 0):+.4f}")
    print(f"  Oracle gap vs AugMix: {(aug_mCE or 0)-(oracle_mCE or 0):+.4f}")

# -- D. DCM type accuracy on GTSRB-C -----------------------------------------
print("\n=== D. DCM TYPE ACCURACY ON GTSRB-C ===")
dcm_correct = dcm_total = 0
dcm_per_type = {}
overall_dcm = 0.0
if 'dccr_final_proposed' in loaded:
    dcm_model = loaded['dccr_final_proposed']
    for ct in CORRUPTION_TYPES:
        ct_idx = CORRUPTION_TYPES.index(ct)
        type_correct = type_total = 0
        for sv in SEVERITIES:
            items = index_lookup[ct][sv]
            for i in range(0, len(items), 256):
                batch = items[i:i+256]
                imgs = []
                for path, _ in batch:
                    try:
                        img = TF(Image.open(path).convert('RGB'))
                    except:
                        img = torch.zeros(3, 64, 64)
                    imgs.append(img)
                x = torch.stack(imgs).to(DEVICE)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    _, type_logits, _, _ = dcm_model(x)
                preds = type_logits.argmax(1)
                type_correct += (preds == ct_idx).sum().item()
                type_total   += len(imgs)
                dcm_correct  += (preds == ct_idx).sum().item()
                dcm_total    += len(imgs)
        dcm_per_type[ct] = type_correct / max(type_total, 1)
        print(f"  {ct:<25s}: {dcm_per_type[ct]:.3f}")
    overall_dcm = dcm_correct / max(dcm_total, 1)
    print(f"\n  Overall DCM type accuracy: {overall_dcm:.4f}")
    print(f"  Random baseline (1/15):    {1/15:.4f}")
    print(f"  Gain over random:          {overall_dcm - 1/15:+.4f}")

# -- E. ECE calibration ------------------------------------------------------
print("\n=== E. ECE CALIBRATION ===")
def compute_ece(model, loader, n_bins=15):
    confs, accs = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.cuda.amp.autocast():
                out = model(x)
                logits = out[0] if isinstance(out,(tuple,list)) else out
            probs = F.softmax(logits, dim=1)
            conf, pred = probs.max(1)
            confs.extend(conf.cpu().tolist())
            accs.extend((pred == y).cpu().tolist())
    confs = np.array(confs)
    accs  = np.array(accs)
    bins  = np.linspace(0, 1, n_bins + 1)
    ece   = 0.0
    for i in range(n_bins):
        mask = (confs >= bins[i]) & (confs < bins[i+1])
        if mask.sum() == 0:
            continue
        ece += mask.sum() / len(confs) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)

ece_results = {}
for name, model in loaded.items():
    ece = compute_ece(model, clean_ld)
    ece_results[name] = ece
    print(f"  {name:<30s}: ECE={ece:.4f}")

# -- F. Per-severity accuracy curves -----------------------------------------
print("\n=== F. PER-SEVERITY ACCURACY ===")
sev_curves = {}
for name, model in loaded.items():
    sev_curves[name] = {}
    for sv in SEVERITIES:
        accs = []
        for ct in CORRUPTION_TYPES:
            items = index_lookup[ct][sv]
            if items:
                acc = eval_accuracy(model, items)
                accs.append(acc)
        sev_curves[name][sv] = float(np.mean(accs)) if accs else None

for name in loaded:
    row = [f"{sev_curves[name].get(sv, 0):.3f}" for sv in SEVERITIES]
    print(f"  {name:<30s}: sev1-5 = {' '.join(row)}")

# -- G. CURE-TSR (real or synthetic) -----------------------------------------
print("\n=== G. CURE-TSR EVALUATION ===")
CURE_DIR = 'data/cure_tsr'
IS_SYNTHETIC = os.path.exists(os.path.join(CURE_DIR, 'IS_SYNTHETIC.txt'))
cure_results = {}
cure_conditions = sorted([d for d in os.listdir(CURE_DIR)
                           if os.path.isdir(os.path.join(CURE_DIR, d))])
if cure_conditions:
    for name, model in loaded.items():
        cond_accs = []
        for cond in cure_conditions:
            cond_path = os.path.join(CURE_DIR, cond)
            items = []
            for img_f in glob.glob(os.path.join(cond_path, '**', '*.jpg'),
                                   recursive=True)[:200]:
                parts = img_f.split(os.sep)
                try:
                    label = int(parts[-2])
                except:
                    label = 0
                items.append((img_f, label))
            if items:
                acc = eval_accuracy(model, items)
                cond_accs.append(acc)
        cure_results[name] = float(np.mean(cond_accs)) if cond_accs else None
    for name, acc in cure_results.items():
        tag = '(synthetic)' if IS_SYNTHETIC else '(real)'
        val = f"{acc:.4f}" if acc is not None else "N/A"
        print(f"  {name:<30s}: CURE-TSR {tag} acc = {val}")
else:
    print("  CURE-TSR directory empty or not found")
    IS_SYNTHETIC = True

# -- H. MEMO evaluation (5 types x 3 severities) ----------------------------
print("\n=== H. MEMO EVALUATION (5 representative types, sev 1,3,5) ===")
import copy

def memo_predict(model, img_pil, n_aug=16, lr=1e-5, steps=1):
    adapted = copy.deepcopy(model)
    adapted.train()
    for name, p in adapted.named_parameters():
        if 'bn' not in name and 'norm' not in name:
            p.requires_grad = False
    bn_params = [p for n,p in adapted.named_parameters()
                 if p.requires_grad]
    if not bn_params:
        adapted.eval()
        with torch.no_grad():
            x = TF(img_pil).unsqueeze(0).to(DEVICE)
            out = adapted(x)
            logits = out[0] if isinstance(out,(tuple,list)) else out
        return logits.argmax(1).item()

    opt = torch.optim.SGD(bn_params, lr=lr)
    aug_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(64, padding=8),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    augs = torch.stack([aug_tf(img_pil) for _ in range(n_aug)]).to(DEVICE)
    for _ in range(steps):
        with torch.cuda.amp.autocast():
            out = adapted(augs)
            logits = out[0] if isinstance(out,(tuple,list)) else out
            probs = F.softmax(logits, dim=1).mean(0, keepdim=True)
            ent = -(probs * torch.log(probs + 1e-8)).sum()
        opt.zero_grad()
        ent.backward()
        opt.step()
    adapted.eval()
    x = TF(img_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), torch.cuda.amp.autocast():
        out = adapted(x)
        logits = out[0] if isinstance(out,(tuple,list)) else out
    del adapted
    return logits.argmax(1).item()

memo_types = ['gaussian_noise','fog','motion_blur','snow','jpeg_compression']
memo_sevs  = [1, 3, 5]
memo_results = {}
if 'baseline_augmix' in loaded:
    memo_model = loaded['baseline_augmix']
    memo_correct = memo_total = 0
    for ct in memo_types:
        for sv in memo_sevs:
            items = index_lookup[ct][sv][:100]
            for path, lbl in items:
                try:
                    img = Image.open(path).convert('RGB').resize((64,64))
                    pred = memo_predict(memo_model, img)
                    memo_correct += int(pred == lbl)
                    memo_total   += 1
                except Exception as e:
                    pass
            print(f"  MEMO {ct} sev={sv}: done ({len(items)} imgs)")
    memo_acc = memo_correct / max(memo_total, 1)
    print(f"  MEMO (AugMix base): acc={memo_acc:.4f} "
          f"on {memo_total} images ({len(memo_types)} types x 3 sevs x 100)")
    memo_results = {'memo_acc': memo_acc, 'n_images': memo_total}
else:
    print("  MEMO skipped (baseline_augmix not loaded)")

# -- Save all results --------------------------------------------------------
results = {
    'clean_accuracy':  clean_results,
    'mCE':             {k: float(v) if v is not None else None for k, v in mCE.items()},
    'oracle_mCE':      float(oracle_mCE) if oracle_mCE is not None else None,
    'estimated_mCE':   float(est_mCE) if est_mCE is not None else None,
    'oracle_gap':      float((oracle_mCE or 0)-(est_mCE or 0)) if oracle_mCE is not None else None,
    'oracle_gap_vs_augmix': float((aug_mCE or 0)-(oracle_mCE or 0)) if oracle_mCE is not None else None,
    'dcm_type_acc':    float(overall_dcm) if overall_dcm else None,
    'dcm_per_type':    {k: float(v) for k,v in dcm_per_type.items()},
    'ece':             {k: float(v) for k,v in ece_results.items()},
    'sev_curves':      {name: {str(sv): v for sv, v in curves.items()}
                        for name, curves in sev_curves.items()},
    'cure_tsr':        {k: v for k,v in cure_results.items()},
    'cure_is_synthetic': IS_SYNTHETIC,
    'memo':            memo_results,
    'gtsrb_c_per_type_sev': {
        name: {ct: {str(sv): float(gtsrb_c_results[name].get(ct,{}).get(sv,0))
                    for sv in SEVERITIES}
               for ct in CORRUPTION_TYPES}
        for name in loaded
    }
}
os.makedirs('results/raw', exist_ok=True)
with open('results/raw/v3_full_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\n[EVAL] Saved: results/raw/v3_full_results.json")

# -- Print final summary -----------------------------------------------------
print("\n" + "="*60)
print("FINAL EVALUATION SUMMARY")
print("="*60)
augmix_mCE = mCE.get('baseline_augmix', 1.0) or 1.0
v3_mCE     = mCE.get('dccr_final_proposed', 1.0) or 1.0
gap        = augmix_mCE - v3_mCE
print(f"  baseline_clean mCE:    {mCE.get('baseline_clean', 1.0):.4f}")
print(f"  baseline_augmix mCE:   {augmix_mCE:.4f}")
print(f"  se_resnet50 mCE:       {mCE.get('se_resnet50_augmix', 0):.4f}")
print(f"  dccr_final_proposed mCE:  {v3_mCE:.4f}")
print(f"  mCE gap vs AugMix:     {gap:+.4f}")
if oracle_mCE is not None:
    print(f"  Oracle mCE:            {oracle_mCE:.4f}")
    print(f"  Oracle gap (est-oracle):{v3_mCE - oracle_mCE:+.4f}")
    print(f"  Oracle gap vs AugMix:  {augmix_mCE - oracle_mCE:+.4f}")
if overall_dcm:
    print(f"  DCM type accuracy:     {overall_dcm:.4f}  (random={1/15:.4f})")
print(f"  AugMix ECE:            {ece_results.get('baseline_augmix',0):.4f}")
print(f"  v3 ECE:                {ece_results.get('dccr_final_proposed',0):.4f}")

print("\n--- GO / NO-GO ---")
if gap >= 0.08 and overall_dcm > 0.40:
    print("  *** FULL GO *** - strong mCE gap + functional DCM")
elif gap >= 0.05:
    print("  ** CONDITIONAL GO ** - mCE gap real, DCM partially functional")
else:
    print("  NO-GO - mCE gap insufficient")
print("="*60)
print("\nPHASE 2 COMPLETE")
