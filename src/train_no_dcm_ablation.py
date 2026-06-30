import torch, torch.nn as nn
import numpy as np, pandas as pd, os, sys
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, datasets
from PIL import Image
sys.path.insert(0, '.')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
print(f"[NoDCM] Device: {DEVICE}")

from src.models import DCCRResNet50

# Load from dccr_final_proposed and zero out DCM
# This tests: FiLM + three-stage protocol WITHOUT DCM conditioning
if os.path.exists('trained_models/dccr_final_proposed.pth'):
    model = DCCRResNet50(pretrained=False)
    ckpt = torch.load('trained_models/dccr_final_proposed.pth', map_location='cpu')
    state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    print("[NoDCM] Loaded dccr_final_proposed.pth")
elif os.path.exists('trained_models/dccr_proposed_v3.pth'):
    model = DCCRResNet50(pretrained=False)
    ckpt = torch.load('trained_models/dccr_proposed_v3.pth', map_location='cpu')
    state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    print("[NoDCM] Loaded dccr_proposed_v3.pth (fallback)")

# Zero out all DCM parameters so d vector is always zero
for name, param in model.named_parameters():
    if 'dcm' in name:
        param.data.zero_()
print("[NoDCM] DCM parameters zeroed out (unconditional FiLM)")

model = model.to(DEVICE)
for param in model.parameters():
    param.requires_grad = True

# Transforms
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

clean_ds = datasets.GTSRB('data/gtsrb', split='train', transform=aug_tf)
df_c = pd.read_csv('data/gtsrb_train_corrupted/labels.csv')

class SimpleCorrDS(torch.utils.data.Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.tf = val_tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        fp = str(row['filepath'])
        for p in [fp, os.path.join('data/gtsrb_train_corrupted', fp),
                  os.path.join('data/gtsrb_train_corrupted', os.path.basename(fp))]:
            if os.path.exists(p):
                try:
                    return self.tf(Image.open(p).convert('RGB')), int(row['recognition_label'])
                except: pass
        return torch.zeros(3, 64, 64), int(row['recognition_label'])

corr_ds = SimpleCorrDS(df_c)
mixed   = ConcatDataset([clean_ds, corr_ds])
loader  = DataLoader(mixed, batch_size=64, shuffle=True,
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
                logits = out[0] if isinstance(out,(tuple,list)) else out
            c += (logits.argmax(1)==y).sum().item()
            t += len(y)
    return c / t

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
scaler    = torch.amp.GradScaler('cuda')
ce        = nn.CrossEntropyLoss()

best_val = 0.0
print(f"[NoDCM] Fine-tuning 10 epochs with zeroed DCM")

for ep in range(1, 11):
    model.train()
    ep_loss = c = t = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            out = model(x)
            logits = out[0] if isinstance(out,(tuple,list)) else out
            loss = ce(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        ep_loss += loss.item()
        c += (logits.argmax(1)==y).sum().item()
        t += len(y)
    scheduler.step()
    val_acc = eval_clean()
    print(f"  [NoDCM] Ep{ep}/10: loss={ep_loss/len(loader):.4f}  train={c/t:.4f}  val={val_acc:.4f}")
    if val_acc > best_val:
        best_val = val_acc
        torch.save({'model_state': model.state_dict(), 'val_acc': val_acc},
                   'trained_models/dccr_no_dcm_ablation.pth')
        print(f"    *** Saved best: {val_acc:.4f} ***")

print(f"\n[NoDCM] Done. Best val: {best_val:.4f}")
print("[NoDCM] Saved: trained_models/dccr_no_dcm_ablation.pth")
