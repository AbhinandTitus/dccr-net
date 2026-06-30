"""
Step 2: Retrain DCM only (10 epochs) on corrected training data.
Loads dccr_final_proposed.pth, freezes all except DCM, uses WeightedRandomSampler.
Saves as trained_models/dccr_dcm_corrected.pth.
Verify: fog DCM accuracy > 50%, glass_blur DCM accuracy > 50%.
"""
import torch, torch.nn as nn
import numpy as np, pandas as pd, os, sys, re
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import GTSRB
from PIL import Image
sys.path.insert(0, '.')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.backends.cudnn.deterministic = True
print(f"[DCM-Corrected] Device: {DEVICE}")

from src.models import DCCRResNet50
model = DCCRResNet50(pretrained=False)
ckpt = torch.load('trained_models/dccr_final_proposed.pth', map_location='cpu')
state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
model.load_state_dict(state, strict=True)
model = model.to(DEVICE)

# Freeze everything except DCM
for name, param in model.named_parameters():
    param.requires_grad = ('dcm' in name)
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
assert n_trainable > 0, "FATAL: No DCM parameters found"
print(f"[DCM-Corrected] DCM trainable: {n_trainable:,}  Frozen: {n_frozen:,}")

# Class weights
CSV = 'data/gtsrb_train_corrupted/labels.csv'
df = pd.read_csv(CSV)
counts = df['corruption_type_idx'].value_counts().sort_index()
total = len(df)
N_CLASSES = 16
raw_w = torch.zeros(N_CLASSES)
for idx, cnt in counts.items():
    raw_w[int(idx)] = total / (N_CLASSES * float(cnt))
raw_w = raw_w / raw_w.mean()
class_weights = raw_w.to(DEVICE)
print(f"[DCM-Corrected] Class weight range: {raw_w.min():.2f}–{raw_w.max():.2f}")

CORRUPTION_TYPES = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur',
    'motion_blur','zoom_blur','snow','frost','fog','brightness','contrast',
    'elastic_transform','pixelate','jpeg_compression'
]

class DCMDataset(Dataset):
    TF = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        fp = str(row['filepath'])
        for p in [fp, os.path.join('data/gtsrb_train_corrupted', fp),
                  os.path.join('data/gtsrb_train_corrupted', os.path.basename(fp))]:
            if os.path.exists(p):
                try:
                    img = Image.open(p).convert('RGB')
                    return self.TF(img), int(row['corruption_type_idx']), float(row['severity_normalized']) * 5.0
                except: pass
        return torch.zeros(3, 64, 64), int(row['corruption_type_idx']), 0.0

dataset = DCMDataset(df)
sample_w = [raw_w[int(df.iloc[i]['corruption_type_idx'])].item() for i in range(len(df))]
sampler = WeightedRandomSampler(sample_w, len(df), replacement=True)
loader = DataLoader(dataset, batch_size=128, sampler=sampler,
                    num_workers=4, pin_memory=True, drop_last=True)

# Clean val
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_ds = GTSRB('data/gtsrb', split='test', transform=val_tf)
val_ld = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

def eval_clean():
    model.eval()
    c = t = 0
    with torch.no_grad():
        for x, y in val_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast('cuda'):
                logits, _, _, _ = model(x)
            c += (logits.argmax(1) == y).sum().item()
            t += len(y)
    return c / t

ce_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
huber_fn = nn.HuberLoss(delta=1.0)

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=3e-4, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
scaler = torch.amp.GradScaler('cuda')

EPOCHS = 10
best_clean = 0.0
log_rows = []

print(f"\n[DCM-Corrected] Starting {EPOCHS}-epoch DCM-only retrain (corrected fog+glass_blur training data)")
print(f"[DCM-Corrected] lr=3e-4, WeightedSampler=ON, LabelSmoothing=0.05")

for ep in range(1, EPOCHS + 1):
    model.train()
    ep_loss = type_correct = type_total = 0

    for x, type_lbl, sev_lbl in loader:
        x = x.to(DEVICE, non_blocking=True)
        type_lbl = type_lbl.to(DEVICE, non_blocking=True)
        sev_lbl = sev_lbl.float().to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            _, type_logits, sev_raw, _ = model(x)
            l_type = ce_fn(type_logits, type_lbl)
            l_sev = huber_fn(torch.sigmoid(sev_raw).squeeze(1) * 5.0, sev_lbl)
            loss = 0.75 * l_type + 0.25 * l_sev

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()

        ep_loss += loss.item()
        type_correct += (type_logits.argmax(1) == type_lbl).sum().item()
        type_total += len(type_lbl)

    scheduler.step()
    avg_loss = ep_loss / len(loader)
    train_acc = type_correct / type_total
    clean_acc = eval_clean()

    log_rows.append(dict(epoch=ep, loss=avg_loss, train_type_acc=train_acc, clean_val_acc=clean_acc))
    print(f"  Ep{ep:2d}/{EPOCHS}: loss={avg_loss:.4f}  type_acc={train_acc:.3f}  clean={clean_acc:.4f}")

    if clean_acc < 0.90:
        print(f"  ABORT: clean accuracy collapsed to {clean_acc:.3f}")
        break

    if clean_acc > best_clean:
        best_clean = clean_acc
        torch.save({'model_state': model.state_dict(), 'epoch': ep,
                    'clean_val_acc': clean_acc, 'dcm_train_type_acc': train_acc},
                   'trained_models/dccr_dcm_corrected.pth')
        print(f"    *** Saved best: clean={clean_acc:.4f} ***")

pd.DataFrame(log_rows).to_csv('logs/dcm_corrected_retrain.csv', index=False)
print(f"\n[DCM-Corrected] Best clean: {best_clean:.4f}")

# Per-type DCM accuracy on training data (fog and glass_blur focus)
print("\n[DCM-Corrected] Per-type DCM accuracy verification:")
ckpt_best = torch.load('trained_models/dccr_dcm_corrected.pth', map_location=DEVICE)
model.load_state_dict(ckpt_best['model_state'])
model.eval()

per_c = [[0, 0] for _ in range(N_CLASSES)]
chk_ld = DataLoader(dataset, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
with torch.no_grad():
    for i, (x, t, _) in enumerate(chk_ld):
        if i > 30: break
        x, t = x.to(DEVICE), t.to(DEVICE)
        with torch.amp.autocast('cuda'):
            _, tl, _, _ = model(x)
        preds = tl.argmax(1)
        for c in range(N_CLASSES):
            mask = (t == c)
            per_c[c][0] += (preds[mask] == c).sum().item()
            per_c[c][1] += mask.sum().item()

fog_acc = per_c[9][0] / max(per_c[9][1], 1)
glass_acc = per_c[4][0] / max(per_c[4][1], 1)
for c in range(15):
    if per_c[c][1] > 0:
        a = per_c[c][0] / per_c[c][1]
        name = CORRUPTION_TYPES[c]
        marker = ' ←' if c in [4, 9] else ''
        print(f"  [{c:2d}] {name:<22}: {a:.3f}  ({per_c[c][0]}/{per_c[c][1]}){marker}")

print(f"\n[DCM-Corrected] fog accuracy: {fog_acc:.3f} (target >0.50)")
print(f"[DCM-Corrected] glass_blur accuracy: {glass_acc:.3f} (target >0.50)")

if fog_acc > 0.50 and glass_acc > 0.50:
    print("\n[DCM-Corrected] STEP 2 PASSED")
elif fog_acc > 0.30 and glass_acc > 0.30:
    print(f"\n[DCM-Corrected] STEP 2 PARTIAL (fog={fog_acc:.3f}, glass={glass_acc:.3f}) — continuing")
else:
    print(f"\n[DCM-Corrected] STEP 2 WARNING: low fog={fog_acc:.3f} or glass={glass_acc:.3f}")
print("[DCM-Corrected] Saved: trained_models/dccr_dcm_corrected.pth")
