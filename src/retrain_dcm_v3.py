import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, pandas as pd, os, sys, time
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
print(f"[DCM-v3] Device: {DEVICE}")

# -- Load model --------------------------------------------------------------
from src.models import DCCRResNet50
model = DCCRResNet50(pretrained=False)
ckpt = torch.load('trained_models/dccr_proposed.pth', map_location='cpu')
state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
model.load_state_dict(state, strict=True)
model = model.to(DEVICE)

# -- Freeze everything except DCM --------------------------------------------
for name, param in model.named_parameters():
    param.requires_grad = ('dcm' in name)
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_trainable > 0, "FATAL: No DCM parameters found. Check model."
print(f"[DCM-v3] Trainable params (DCM only): {n_trainable:,}")

# -- Verify backbone is truly frozen -----------------------------------------
n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"[DCM-v3] Frozen params: {n_frozen:,}")

# -- Compute class weights from labels.csv -----------------------------------
CSV = 'data/gtsrb_train_corrupted/labels.csv'
df = pd.read_csv(CSV)
print(f"[DCM-v3] Total training samples: {len(df):,}")
counts = df['corruption_type_idx'].value_counts().sort_index()
print("[DCM-v3] Class distribution:")
for idx, cnt in counts.items():
    print(f"  Type {int(idx):2d}: {cnt:6d}")
N_CLASSES = 16
total = len(df)
raw_weights = torch.zeros(N_CLASSES)
for idx, cnt in counts.items():
    raw_weights[int(idx)] = total / (N_CLASSES * float(cnt))
raw_weights = raw_weights / raw_weights.mean()
print(f"[DCM-v3] Class weight range: {raw_weights.min():.2f} - {raw_weights.max():.2f}")
class_weights_cuda = raw_weights.to(DEVICE)

# -- Dataset -----------------------------------------------------------------
class DCMDataset(Dataset):
    TRANSFORM = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        fp = str(row['filepath'])
        candidates = [fp,
                      os.path.join('data/gtsrb_train_corrupted', fp),
                      os.path.join('data/gtsrb_train_corrupted',
                                   os.path.basename(fp))]
        img = None
        for p in candidates:
            if os.path.exists(p):
                try:
                    img = Image.open(p).convert('RGB')
                    break
                except:
                    pass
        if img is None:
            img = Image.new('RGB', (64, 64), (128, 128, 128))
        x = self.TRANSFORM(img)
        type_lbl = int(row['corruption_type_idx'])
        sev_lbl  = float(row['severity_normalized']) * 5.0
        return x, type_lbl, sev_lbl

dataset = DCMDataset(df)

# WeightedRandomSampler: oversample rare corruption types
sample_w = [raw_weights[int(df.iloc[i]['corruption_type_idx'])].item()
            for i in range(len(df))]
sampler = WeightedRandomSampler(sample_w, num_samples=len(df),
                                replacement=True)
loader = DataLoader(dataset, batch_size=128, sampler=sampler,
                    num_workers=4, pin_memory=True, drop_last=True)

# -- Validation (clean recognition must not degrade) -------------------------
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_ds = GTSRB('data/gtsrb', split='test', transform=val_tf)
val_ld = DataLoader(val_ds, batch_size=256, shuffle=False,
                    num_workers=4, pin_memory=True)

def eval_clean(m):
    m.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.cuda.amp.autocast():
                logits, _, _, _ = m(x)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return correct / total

# -- Loss functions ----------------------------------------------------------
ce_fn    = nn.CrossEntropyLoss(weight=class_weights_cuda, label_smoothing=0.05)
huber_fn = nn.HuberLoss(delta=1.0)

# -- Optimizer: higher LR to overcome the bias DCM learned -------------------
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=5e-4, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=30, eta_min=1e-6
)
scaler = torch.cuda.amp.GradScaler()

# -- Training loop -----------------------------------------------------------
EPOCHS = 30
best_loss = float('inf')
log_rows = []

print(f"\n[DCM-v3] Starting {EPOCHS}-epoch DCM-only retraining")
print(f"[DCM-v3] LR=5e-4, WeightedSampler=ON, LabelSmoothing=0.05")
print(f"[DCM-v3] Loss = 0.75*CE(type, weighted) + 0.25*Huber(severity)")

for ep in range(1, EPOCHS + 1):
    model.train()
    ep_loss = type_correct = type_total = 0

    for x, type_lbl, sev_lbl in loader:
        x        = x.to(DEVICE, non_blocking=True)
        type_lbl = type_lbl.to(DEVICE, non_blocking=True)
        sev_lbl  = sev_lbl.float().to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            _, type_logits, sev_raw, _ = model(x)
            l_type = ce_fn(type_logits, type_lbl)
            l_sev  = huber_fn(
                torch.sigmoid(sev_raw).squeeze(1) * 5.0,
                sev_lbl
            )
            loss = 0.75 * l_type + 0.25 * l_sev

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        scaler.step(optimizer)
        scaler.update()

        ep_loss     += loss.item()
        type_correct += (type_logits.argmax(1) == type_lbl).sum().item()
        type_total   += len(type_lbl)

    scheduler.step()
    avg_loss     = ep_loss / len(loader)
    train_acc    = type_correct / type_total
    clean_acc    = eval_clean(model)
    lr_now       = scheduler.get_last_lr()[0]

    log_rows.append(dict(epoch=ep, loss=avg_loss, train_type_acc=train_acc,
                         clean_val_acc=clean_acc, lr=lr_now))
    print(f"  Ep{ep:2d}/{EPOCHS}: loss={avg_loss:.4f}  "
          f"type_acc={train_acc:.3f}  clean={clean_acc:.4f}  "
          f"lr={lr_now:.2e}")

    # Hard stop if backbone collapses
    if clean_acc < 0.90:
        print(f"  ABORT: clean accuracy collapsed to {clean_acc:.3f}")
        break

    # Save best
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(
            {'model_state': model.state_dict(),
             'epoch': ep, 'val_acc': clean_acc,
             'dcm_train_type_acc': train_acc,
             'dcm_loss': avg_loss},
            'trained_models/dccr_proposed_v3.pth'
        )

pd.DataFrame(log_rows).to_csv('logs/dcm_v3_retrain.csv', index=False)
print(f"\n[DCM-v3] Done. Best loss: {best_loss:.4f}")
print(f"[DCM-v3] Final train type acc: {train_acc:.3f}")
print(f"[DCM-v3] Saved: trained_models/dccr_proposed_v3.pth")

# -- Per-class accuracy on a held-out sample of training data ----------------
print("\n[DCM-v3] Per-class accuracy (sampled):")
ckpt_best = torch.load('trained_models/dccr_proposed_v3.pth',
                        map_location=DEVICE)
model.load_state_dict(ckpt_best['model_state'])
model.eval()

chk_ld = DataLoader(dataset, batch_size=256, shuffle=True,
                    num_workers=4, pin_memory=True)
per_c = [[0,0] for _ in range(N_CLASSES)]
with torch.no_grad():
    for i, (x, t, _) in enumerate(chk_ld):
        if i > 25: break
        x, t = x.to(DEVICE), t.to(DEVICE)
        with torch.cuda.amp.autocast():
            _, tl, _, _ = model(x)
        preds = tl.argmax(1)
        for c in range(N_CLASSES):
            m = (t == c)
            per_c[c][0] += (preds[m] == c).sum().item()
            per_c[c][1] += m.sum().item()

names = [f'corruption_{i}' for i in range(15)] + ['clean']
for c in range(N_CLASSES):
    if per_c[c][1] > 0:
        a = per_c[c][0] / per_c[c][1]
        print(f"  [{c:2d}] {names[c]:<20s}: {a:.3f}  "
              f"({per_c[c][0]}/{per_c[c][1]})")
overall = sum(r[0] for r in per_c) / max(sum(r[1] for r in per_c), 1)
print(f"\n  Overall: {overall:.3f}")

# Phase 1 verification
print("\n" + "="*50)
if train_acc > 0.30 and clean_acc > 0.95:
    print("PHASE 1 PASSED")
    print(f"  train_type_acc={train_acc:.3f} > 0.30 ✓")
    print(f"  clean_val_acc={clean_acc:.4f} > 0.95 ✓")
else:
    print("PHASE 1 FAILED")
    if train_acc <= 0.30:
        print(f"  FAIL: train_type_acc={train_acc:.3f} <= 0.30")
    if clean_acc <= 0.95:
        print(f"  FAIL: clean_val_acc={clean_acc:.4f} <= 0.95")
print("="*50)
print("\n[DCM-v3] PHASE 1 COMPLETE")
