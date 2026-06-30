"""
Augmentations: AugMix, AugMax, MEMO for DCCR-Net project.
"""
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageOps


# ---------------------------------------------------------------------------
# AugMix operations (PIL-based)
# ---------------------------------------------------------------------------
def _augmix_ops():
    """Returns a list of augmentation functions."""
    def rotate(img, mag):
        return img.rotate(mag * 30 - 15)

    def translate_x(img, mag):
        v = int(mag * img.width * 0.3)
        return img.transform(img.size, Image.AFFINE, (1, 0, v, 0, 1, 0))

    def translate_y(img, mag):
        v = int(mag * img.height * 0.3)
        return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, v))

    def shear_x(img, mag):
        v = mag * 0.3 - 0.15
        return img.transform(img.size, Image.AFFINE, (1, v, 0, 0, 1, 0))

    def equalize(img, mag):
        return ImageOps.equalize(img)

    def posterize(img, mag):
        bits = max(1, int(4 - mag * 2))
        return ImageOps.posterize(img, bits)

    def solarize(img, mag):
        threshold = int(256 - mag * 128)
        return ImageOps.solarize(img, threshold)

    def autocontrast(img, mag):
        return ImageOps.autocontrast(img)

    def sharpness(img, mag):
        return ImageEnhance.Sharpness(img).enhance(1 + mag * 2 - 1)

    def color(img, mag):
        return ImageEnhance.Color(img).enhance(1 + mag * 2 - 1)

    def brightness(img, mag):
        return ImageEnhance.Brightness(img).enhance(1 + mag * 1.5 - 0.75)

    def contrast(img, mag):
        return ImageEnhance.Contrast(img).enhance(1 + mag * 1.5 - 0.75)

    return [rotate, translate_x, translate_y, shear_x,
            equalize, posterize, solarize, autocontrast,
            sharpness, color, brightness, contrast]


_AUG_OPS = _augmix_ops()


def augmix_chain(img: Image.Image, width: int = 3, depth: int = -1,
                 alpha: float = 1.0) -> Image.Image:
    """Apply a random chain of augmentations and mix the result."""
    ws = np.float32(np.random.dirichlet([alpha] * width))
    m = np.float32(np.random.beta(alpha, alpha))
    mixed = np.zeros_like(np.array(img, dtype=np.float32))
    for w in ws:
        img_aug = img.copy()
        d = depth if depth > 0 else random.randint(1, 3)
        for _ in range(d):
            op = random.choice(_AUG_OPS)
            mag = random.random()
            try:
                img_aug = op(img_aug, mag)
            except Exception:
                pass
        mixed += w * np.array(img_aug, dtype=np.float32)
    mixed = mixed.clip(0, 255).astype(np.uint8)
    orig = np.array(img, dtype=np.float32)
    result = (m * orig + (1 - m) * mixed).clip(0, 255).astype(np.uint8)
    return Image.fromarray(result)


class AugMixDataset(Dataset):
    """Wraps a dataset and returns (clean, aug1, aug2, label) tuples."""
    def __init__(self, base_dataset: Dataset, preprocess: transforms.Compose,
                 no_jsd: bool = False):
        self.base = base_dataset
        self.preprocess = preprocess
        self.no_jsd = no_jsd
        self.to_pil = transforms.ToPILImage()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        # img may be a PIL Image or tensor
        if not isinstance(img, Image.Image):
            img = self.to_pil(img)
        clean = self.preprocess(img)
        if self.no_jsd:
            return clean, label
        aug1 = self.preprocess(augmix_chain(img))
        aug2 = self.preprocess(augmix_chain(img))
        return clean, aug1, aug2, label


def jsd_loss(logits_clean: torch.Tensor, logits_aug1: torch.Tensor,
             logits_aug2: torch.Tensor, lam: float = 12.0) -> torch.Tensor:
    """Jensen-Shannon Divergence consistency loss (AugMix)."""
    p_clean = F.softmax(logits_clean, dim=1)
    p_aug1 = F.softmax(logits_aug1, dim=1)
    p_aug2 = F.softmax(logits_aug2, dim=1)
    m = (p_clean + p_aug1 + p_aug2) / 3.0
    m = m.clamp(1e-8, 1.0)

    def kl(p, m):
        return (p * (p.clamp(1e-8).log() - m.log())).sum(dim=1).mean()

    jsd = (kl(p_clean, m) + kl(p_aug1, m) + kl(p_aug2, m)) / 3.0
    return lam * jsd


# ---------------------------------------------------------------------------
# AugMax: adversarial augmentation selection
# ---------------------------------------------------------------------------
def augmax_select(model: nn.Module, images: torch.Tensor,
                  labels: torch.Tensor, device: torch.device,
                  n_candidates: int = 4) -> torch.Tensor:
    """
    For each batch, generate n_candidates augmented versions and pick the one
    that maximises cross-entropy loss (worst-case augmentation).
    Returns the worst-case augmented batch.
    """
    model.eval()
    best_loss = None
    best_imgs = None
    to_pil = transforms.ToPILImage()
    unnorm = transforms.Compose([
        transforms.Normalize(mean=[0., 0., 0.], std=[1/0.229, 1/0.224, 1/0.225]),
        transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1., 1., 1.]),
    ])
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

    with torch.no_grad():
        for _ in range(n_candidates):
            aug_list = []
            for img_t in images:
                img_pil = to_pil(unnorm(img_t.cpu()).clamp(0, 1))
                aug_pil = augmix_chain(img_pil, width=2, depth=2)
                aug_list.append(norm(transforms.ToTensor()(aug_pil)))
            aug_batch = torch.stack(aug_list, dim=0).to(device)
            # Handle models that return tuples
            out = model(aug_batch)
            if isinstance(out, (list, tuple)):
                logits = out[0]
            else:
                logits = out
            loss = F.cross_entropy(logits, labels, reduction='none').mean()
            if best_loss is None or loss.item() > best_loss:
                best_loss = loss.item()
                best_imgs = aug_batch

    model.train()
    return best_imgs


# ---------------------------------------------------------------------------
# MEMO: Test-Time Adaptation
# ---------------------------------------------------------------------------
def memo_predict(model: nn.Module, image: torch.Tensor,
                 device: torch.device,
                 n_augmentations: int = 32,
                 lr: float = 1e-5, steps: int = 1) -> torch.Tensor:
    """
    MEMO test-time adaptation.
    - Adapts only BatchNorm weight and bias params.
    - Returns final logits for the (original) image.
    - Does NOT modify the original model.
    """
    import copy
    adapted_model = copy.deepcopy(model)
    adapted_model.to(device)
    adapted_model.train()

    # Collect only BN weight/bias params
    bn_params = []
    for m in adapted_model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            bn_params += [m.weight, m.bias]
    optimizer = torch.optim.SGD(bn_params, lr=lr)

    # Generate augmented versions
    to_pil = transforms.ToPILImage()
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])
    unnorm = transforms.Compose([
        transforms.Normalize(mean=[0., 0., 0.], std=[1/0.229, 1/0.224, 1/0.225]),
        transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1., 1., 1.]),
    ])
    img_pil = to_pil(unnorm(image.squeeze(0).cpu()).clamp(0, 1))
    augs = []
    for _ in range(n_augmentations):
        aug = augmix_chain(img_pil, width=3, depth=2)
        augs.append(norm(transforms.ToTensor()(aug)))
    aug_batch = torch.stack(augs, dim=0).to(device)

    for _ in range(steps):
        optimizer.zero_grad()
        out = adapted_model(aug_batch)
        logits = out[0] if isinstance(out, (list, tuple)) else out
        # Marginal entropy: H( mean(softmax(logits)) )
        probs = F.softmax(logits, dim=1).mean(dim=0)
        entropy = -(probs * probs.clamp(1e-8).log()).sum()
        entropy.backward()
        optimizer.step()

    # Final prediction on the original image
    adapted_model.eval()
    with torch.no_grad():
        out = adapted_model(image.to(device))
        final_logits = out[0] if isinstance(out, (list, tuple)) else out
    return final_logits
