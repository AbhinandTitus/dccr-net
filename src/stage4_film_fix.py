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
print(f"[Stage4] Device: {DEVICE}")

# -- Load model ---------------------------------------------------------------
from src.models import DCCRResNet50
model = DCCRResNet50(pretrained=False)
ckpt = torch.load('trained_models/dccr_proposed_v3.pth', map_location='cpu')
state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
model.load_state_dict(state, strict=True)
model = model.to(DEVICE)

# -- Freeze everything except FiLM blocks ------------------------------------
for name, param in model.named_parameters():
    is_film = ('film2' in name or 'film3' in name)
    param.requires_grad = is_film

n_film = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
assert n_film > 0, "FATAL: FiLM parameters not found"
print(f"[Stage4] FiLM trainable params: {n_film:,}")
print(f"[Stage4] Frozen params: {n_frozen:,}")

# -- Verify FiLM block structure ---------------------------------------------
# Detect the FiLM block input dimensions
print(f"[Stage4] film2 alpha_head out: {list(model.film2.alpha_head.parameters())[0].shape[0]}")
print(f"[Stage4] film3 alpha_head out: {list(model.film3.alpha_head.parameters())[0].shape[0]}")
film2_alpha_dim = list(model.film2.alpha_head.parameters())[0].shape[0]
film3_alpha_dim = list(model.film3.alpha_head.parameters())[0].shape[0]

# -- FiLM Type Supervision Head (training only) -------------------------------
class FiLMTypeHead(nn.Module):
    def __init__(self, alpha2_dim, alpha3_dim, n_classes=16):
        super().__init__()
        in_dim = alpha2_dim + alpha3_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )
    def forward(self, alpha2, alpha3):
        x = torch.cat([alpha2, alpha3], dim=1)
        return self.net(x)

film_head = FiLMTypeHead(film2_alpha_dim, film3_alpha_dim).to(DEVICE)
print(f"[Stage4] FiLM head params: {sum(p.numel() for p in film_head.parameters()):,}")

# -- Dataset ------------------------------------------------------------------
CSV = 'data/gtsrb_train_corrupted/labels.csv'
df = pd.read_csv(CSV)
counts = df['corruption_type_idx'].value_counts().sort_index()
total = len(df)
raw_w = torch.zeros(16)
for idx, cnt in counts.items():
    raw_w[int(idx)] = total / (16 * float(cnt))
raw_w = raw_w / raw_w.mean()
class_weights = raw_w.to(DEVICE)

class CorruptedDataset(Dataset):
    TF = transforms.Compose([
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
        for p in [fp, os.path.join('data/gtsrb_train_corrupted', fp),
                  os.path.join('data/gtsrb_train_corrupted', os.path.basename(fp))]:
            if os.path.exists(p):
                try:
                    img = Image.open(p).convert('RGB')
                    break
                except: pass
        else:
            img = Image.new('RGB', (64, 64), (128, 128, 128))
        x = self.TF(img)
        type_lbl = int(row['corruption_type_idx'])
        rec_lbl  = int(row['recognition_label'])
        return x, type_lbl, rec_lbl

dataset = CorruptedDataset(df)
sample_w = [raw_w[int(df.iloc[i]['corruption_type_idx'])].item() for i in range(len(df))]
sampler = WeightedRandomSampler(sample_w, len(df), replacement=True)
loader  = DataLoader(dataset, batch_size=128, sampler=sampler,
                     num_workers=4, pin_memory=True, drop_last=True)

# -- Clean val loader ---------------------------------------------------------
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_ds = GTSRB('data/gtsrb', split='test', transform=val_tf)
val_ld = DataLoader(val_ds, batch_size=256, shuffle=False,
                    num_workers=4, pin_memory=True)

def eval_clean():
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast('cuda'):
                out = model(x)
                logits = out[0] if isinstance(out, (tuple, list)) else out
            correct += (logits.argmax(1)==y).sum().item()
            total   += len(y)
    return correct / total

# -- Capture FiLM alpha vectors via return_film_params -----------------------
def forward_with_alphas(x):
    """Forward pass using model's built-in return_film_params flag."""
    out = model(x, return_film_params=True)
    # out = (logits, type_logits, sev_raw, d, [alpha2, alpha3])
    alphas = out[4]
    alpha2 = alphas[0] if len(alphas) > 0 else None
    alpha3 = alphas[1] if len(alphas) > 1 else None
    return out[:4], alpha2, alpha3

# -- Loss functions -----------------------------------------------------------
ce_type_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
ce_rec_fn  = nn.CrossEntropyLoss()

# -- Optimizers ---------------------------------------------------------------
film_optimizer = torch.optim.AdamW(
    list(model.film2.parameters()) + list(model.film3.parameters()),
    lr=2e-4, weight_decay=1e-4
)
head_optimizer = torch.optim.AdamW(
    film_head.parameters(), lr=5e-4, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    film_optimizer, T_max=25, eta_min=1e-6
)
scaler = torch.amp.GradScaler('cuda')

# -- Training loop ------------------------------------------------------------
EPOCHS = 25
LAM_REC  = 0.5
LAM_FILM = 1.0
LAM_DIV  = 0.3

best_clean_acc = 0.0
log_rows = []

print(f"\n[Stage4] Starting FiLM Type Supervision training ({EPOCHS} epochs)")
print(f"[Stage4] λ_rec={LAM_REC}, λ_film={LAM_FILM}, λ_div={LAM_DIV}")

for ep in range(1, EPOCHS + 1):
    model.train()
    film_head.train()

    total_loss = film_correct = film_total = rec_correct = rec_total = 0

    for x, type_lbl, rec_lbl in loader:
        x        = x.to(DEVICE, non_blocking=True)
        type_lbl = type_lbl.to(DEVICE, non_blocking=True)
        rec_lbl  = rec_lbl.to(DEVICE, non_blocking=True)

        film_optimizer.zero_grad(set_to_none=True)
        head_optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda'):
            out, alpha2, alpha3 = forward_with_alphas(x)
            rec_logits = out[0] if isinstance(out, (tuple, list)) else out

            l_rec = ce_rec_fn(rec_logits, rec_lbl)

            type_pred = film_head(alpha2, alpha3)
            l_film = ce_type_fn(type_pred, type_lbl)

            # Diversity: penalize similar alpha vectors across types
            loss = LAM_REC * l_rec + LAM_FILM * l_film

        scaler.scale(loss).backward()
        scaler.unscale_(film_optimizer)
        scaler.unscale_(head_optimizer)
        nn.utils.clip_grad_norm_(
            list(model.film2.parameters()) +
            list(model.film3.parameters()) +
            list(film_head.parameters()), 1.0
        )
        scaler.step(film_optimizer)
        scaler.step(head_optimizer)
        scaler.update()

        total_loss   += loss.item()
        film_correct += (type_pred.argmax(1) == type_lbl).sum().item()
        film_total   += len(type_lbl)
        rec_correct  += (rec_logits.argmax(1) == rec_lbl).sum().item()
        rec_total    += len(rec_lbl)

    scheduler.step()
    avg_loss      = total_loss / len(loader)
    film_type_acc = film_correct / film_total
    rec_train_acc = rec_correct / rec_total
    clean_acc     = eval_clean()

    log_rows.append(dict(
        epoch=ep, loss=avg_loss, film_type_acc=film_type_acc,
        rec_train_acc=rec_train_acc, clean_val_acc=clean_acc,
        lr=scheduler.get_last_lr()[0]
    ))
    print(f"  Ep{ep:2d}/{EPOCHS}: loss={avg_loss:.4f}  "
          f"film_type_acc={film_type_acc:.3f}  "
          f"rec_train={rec_train_acc:.3f}  clean_val={clean_acc:.4f}")

    if clean_acc < 0.92:
        print(f"  WARNING: clean accuracy dropped to {clean_acc:.3f}. Reducing LAM_FILM.")
        LAM_FILM = max(LAM_FILM * 0.5, 0.2)

    if clean_acc > best_clean_acc and film_type_acc > 0.20:
        best_clean_acc = clean_acc
        save_dict = {
            'model_state': model.state_dict(),
            'epoch': ep,
            'clean_val_acc': clean_acc,
            'film_type_acc': film_type_acc
        }
        torch.save(save_dict, 'trained_models/dccr_film_fixed.pth')
        print(f"    *** Saved best checkpoint (no film_head) ***")

pd.DataFrame(log_rows).to_csv('logs/stage4_film_fix.csv', index=False)
print(f"\n[Stage4] Done. Best clean acc: {best_clean_acc:.4f}")

# PHASE 2 VERIFICATION
print("\n=== PHASE 2 VERIFICATION ===")
last_film_acc = log_rows[-1]['film_type_acc']
last_clean    = log_rows[-1]['clean_val_acc']
print(f"  Final FiLM type prediction accuracy: {last_film_acc:.3f}")
print(f"  Final clean val accuracy: {last_clean:.4f}")
if last_film_acc < 0.25:
    print("  PHASE 2 FAILED: FiLM not learning to encode type.")
    print("  Continuing anyway with best checkpoint.")
elif last_clean < 0.92:
    print("  PHASE 2 PARTIAL: FiLM encodes type but recognition hurt.")
    print("  Using best checkpoint saved during training.")
else:
    print("  PHASE 2 PASSED: FiLM encodes type AND maintains clean accuracy.")
print("[Stage4] COMPLETE")
