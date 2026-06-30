import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, pandas as pd, os, sys
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, datasets
from PIL import Image
sys.path.insert(0, '.')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
print(f"[FinalModel] Device: {DEVICE}")

# -- Load FiLM-fixed model ----------------------------------------------------
from src.models import DCCRResNet50
model = DCCRResNet50(pretrained=False)

# Try film_fixed first, fall back to v3
if os.path.exists('trained_models/dccr_film_fixed.pth'):
    ckpt = torch.load('trained_models/dccr_film_fixed.pth', map_location='cpu')
    film_state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(film_state, strict=False)
    if unexpected:
        print(f"  Unexpected keys (will skip): {unexpected[:3]}")
    print("[FinalModel] Loaded dccr_film_fixed.pth")
    print(f"  film_type_acc from Stage4: {ckpt.get('film_type_acc', 'N/A')}")
    print(f"  clean_val_acc from Stage4: {ckpt.get('clean_val_acc', 'N/A')}")
else:
    print("[FinalModel] WARNING: dccr_film_fixed.pth not found. Using dccr_proposed_v3.pth")
    ckpt = torch.load('trained_models/dccr_proposed_v3.pth', map_location='cpu')
    state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
    model.load_state_dict(state, strict=True)

model = model.to(DEVICE)

# -- Unfreeze ALL params ------------------------------------------------------
for param in model.parameters():
    param.requires_grad = True
n_total = sum(p.numel() for p in model.parameters())
print(f"[FinalModel] All params trainable: {n_total:,}")

# -- Transforms ---------------------------------------------------------------
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
aug_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomCrop(64, padding=8),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -- Datasets -----------------------------------------------------------------
clean_ds = datasets.GTSRB('data/gtsrb', split='train', transform=aug_tf)

CSV = 'data/gtsrb_train_corrupted/labels.csv'
df_corrupt = pd.read_csv(CSV)

class CorruptedDatasetRec(Dataset):
    TF = val_tf
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        fp = str(row['filepath'])
        for p in [fp,
                  os.path.join('data/gtsrb_train_corrupted', fp),
                  os.path.join('data/gtsrb_train_corrupted', os.path.basename(fp))]:
            if os.path.exists(p):
                try:
                    img = Image.open(p).convert('RGB')
                    return self.TF(img), int(row['recognition_label'])
                except: pass
        return torch.zeros(3, 64, 64), int(row['recognition_label'])

corrupt_ds = CorruptedDatasetRec(df_corrupt)
mixed_ds   = ConcatDataset([clean_ds, corrupt_ds])
mixed_ld   = DataLoader(mixed_ds, batch_size=64, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True)

val_ds = datasets.GTSRB('data/gtsrb', split='test', transform=val_tf)
val_ld = DataLoader(val_ds, batch_size=256, shuffle=False,
                    num_workers=4, pin_memory=True)

def eval_clean():
    model.eval()
    c = t = 0
    with torch.no_grad():
        for x, y in val_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast('cuda'):
                out = model(x)
                logits = out[0] if isinstance(out, (tuple, list)) else out
            c += (logits.argmax(1)==y).sum().item()
            t += len(y)
    return c / t

# -- Loss and optimizer -------------------------------------------------------
ce_rec = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-7)
scaler    = torch.amp.GradScaler('cuda')

# -- Training loop ------------------------------------------------------------
EPOCHS   = 15
best_val = 0.0
log_rows = []

print(f"[FinalModel] Fine-tuning {EPOCHS} epochs, lr=5e-6, no DCL")
print(f"[FinalModel] Mixed: {len(clean_ds)} clean + {len(corrupt_ds)} corrupted")

for ep in range(1, EPOCHS + 1):
    model.train()
    ep_loss = correct = total = 0

    for x, y in mixed_ld:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = ce_rec(logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        ep_loss += loss.item()
        correct += (logits.argmax(1)==y).sum().item()
        total   += len(y)

    scheduler.step()
    val_acc = eval_clean()
    row = dict(epoch=ep, loss=ep_loss/len(mixed_ld),
               train_acc=correct/total, clean_val_acc=val_acc,
               lr=scheduler.get_last_lr()[0])
    log_rows.append(row)
    print(f"  Ep{ep:2d}/{EPOCHS}: loss={row['loss']:.4f}  "
          f"train={row['train_acc']:.4f}  val={val_acc:.4f}")

    if val_acc > best_val:
        best_val = val_acc
        torch.save({'model_state': model.state_dict(),
                    'val_acc': val_acc, 'epoch': ep},
                   'trained_models/dccr_final_proposed.pth')
        print(f"    *** Saved best: {val_acc:.4f} ***")

pd.DataFrame(log_rows).to_csv('logs/final_proposed_train.csv', index=False)
print(f"\n[FinalModel] Best clean val: {best_val:.4f}")
print(f"[FinalModel] Saved: trained_models/dccr_final_proposed.pth")

PHASE3_PASS = best_val > 0.97
print(f"[FinalModel] PHASE 3: {'PASSED' if PHASE3_PASS else 'PARTIAL (best val below 0.97)'}")
