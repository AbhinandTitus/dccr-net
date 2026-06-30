"""
DCCR-Net models (Fix Run v2): FiLM conditioning replaces residual DCCR.

Root cause of v1 failure: DCCR's residual F*alpha + F lets network set
alpha→0 and bypass conditioning. FiLM (alpha*F + beta) has no such bypass.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from typing import Optional, List, Tuple


# ---------------------------------------------------------------------------
# MODEL 1: ResNet50Baseline
# ---------------------------------------------------------------------------
class ResNet50Baseline(nn.Module):
    def __init__(self, num_classes: int = 43, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        backbone.fc = nn.Linear(2048, num_classes)
        self.model = backbone

    def forward(self, x):
        return self.model(x)

    def get_feature_map(self, x):
        m = self.model
        x = m.conv1(x); x = m.bn1(x); x = m.relu(x); x = m.maxpool(x)
        x = m.layer1(x); x = m.layer2(x); x = m.layer3(x); x = m.layer4(x)
        return m.avgpool(x).flatten(1)


# ---------------------------------------------------------------------------
# MODEL 2: SEResNet50
# ---------------------------------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        z = x.mean(dim=[2, 3])
        z = torch.sigmoid(self.fc2(F.relu(self.fc1(z))))
        return x * z.unsqueeze(-1).unsqueeze(-1)


class SEResNet50(nn.Module):
    def __init__(self, num_classes: int = 43, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1,
                                   backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.se2 = SEBlock(512)
        self.se3 = SEBlock(1024)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x))
        x = self.layer4(x)
        return self.fc(self.gap(x).flatten(1))

    def get_feature_map(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x))
        return self.gap(self.layer4(x)).flatten(1)


# ---------------------------------------------------------------------------
# DCM: Degradation Classification Module
# ---------------------------------------------------------------------------
class DegradationClassificationModule(nn.Module):
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(256, 128, 3, stride=2, padding=1)
        self.bn1   = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, 64, 3, stride=2, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.gap   = nn.AdaptiveAvgPool2d(1)
        self.fc    = nn.Linear(64, 32)
        self.type_head = nn.Linear(32, 16)   # 15 corruptions + clean
        self.sev_head  = nn.Linear(32, 1)    # raw severity
        self.embed     = nn.Linear(21, embed_dim)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.gap(x).flatten(1)
        feat = F.relu(self.fc(x))
        type_logits = self.type_head(feat)   # (B, 16)
        sev_raw     = self.sev_head(feat)    # (B, 1)

        t = F.softmax(type_logits, dim=1)    # (B, 16)
        s = torch.sigmoid(sev_raw) * 4.0     # (B, 1) in [0,4]
        bins   = torch.arange(5, device=x.device, dtype=torch.float32)
        s_soft = F.softmax(-torch.abs(bins - s) * 10.0, dim=-1)   # (B,5)
        combined = torch.cat([t, s_soft], dim=1)   # (B, 21)
        d = F.relu(self.embed(combined))            # (B, 32)
        return type_logits, sev_raw, d


# ---------------------------------------------------------------------------
# FiLM Block — NO residual bypass possible
# ---------------------------------------------------------------------------
class FiLMBlock(nn.Module):
    """
    Feature-wise Linear Modulation: output = alpha * F + beta.
    No residual bypass: network cannot trivially ignore d.
    Initialized so alpha≈1, beta≈0 (identity at start).
    """
    def __init__(self, channels: int, embed_dim: int = 32):
        super().__init__()
        C = channels
        self.trunk = nn.Sequential(
            nn.Linear(C + embed_dim, C // 4),
            nn.ReLU(),
            nn.Linear(C // 4, C // 4),
            nn.ReLU(),
        )
        self.alpha_head = nn.Linear(C // 4, C)
        self.beta_head  = nn.Linear(C // 4, C)
        # Init: alpha near 1, beta near 0
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.ones_(self.alpha_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)

    def forward(self, F_map: torch.Tensor, d: torch.Tensor,
                return_params: bool = False):
        z  = F_map.mean(dim=[2, 3])          # (B, C)
        zd = torch.cat([z, d], dim=1)
        h  = self.trunk(zd)
        alpha = self.alpha_head(h)           # (B, C)
        beta  = self.beta_head(h)            # (B, C)
        a = alpha.unsqueeze(-1).unsqueeze(-1)
        b = beta.unsqueeze(-1).unsqueeze(-1)
        out = a * F_map + b
        if return_params:
            return out, alpha, beta
        return out


# ---------------------------------------------------------------------------
# MODEL 3: DCCRResNet50 — now uses FiLM
# ---------------------------------------------------------------------------
class DCCRResNet50(nn.Module):
    def __init__(self, num_classes: int = 43, pretrained: bool = True,
                 film_stages: Optional[List[str]] = None):
        super().__init__()
        if film_stages is None:
            film_stages = ['layer2', 'layer3']
        self.film_stages = film_stages

        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        self.stem   = nn.Sequential(backbone.conv1, backbone.bn1,
                                     backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.gap    = nn.AdaptiveAvgPool2d(1)
        self.fc     = nn.Linear(2048, num_classes)

        self.dcm   = DegradationClassificationModule(embed_dim=32)
        self.film2 = FiLMBlock(512)  if 'layer2' in film_stages else None
        self.film3 = FiLMBlock(1024) if 'layer3' in film_stages else None

    def forward(self, x, oracle_deg_type=None, oracle_sev=None,
                return_film_params: bool = False):
        x  = self.stem(x)
        f1 = self.layer1(x)
        type_logits, sev_raw, d = self.dcm(f1)

        # Oracle override
        if oracle_deg_type is not None:
            t_o = F.one_hot(oracle_deg_type, 16).float()
            s_o = oracle_sev.float().unsqueeze(1) / 5.0 * 4.0
            bins = torch.arange(5, device=x.device, dtype=torch.float32)
            s_soft = F.softmax(-torch.abs(bins - s_o) * 10.0, dim=-1)
            d = F.relu(self.dcm.embed(torch.cat([t_o, s_soft], dim=1)))

        # Layer 2 + FiLM
        f2 = self.layer2(f1)
        alpha2 = beta2 = None
        if self.film2 is not None:
            f2, alpha2, beta2 = self.film2(f2, d, return_params=True)

        # Layer 3 + FiLM
        f3 = self.layer3(f2)
        alpha3 = beta3 = None
        if self.film3 is not None:
            f3, alpha3, beta3 = self.film3(f3, d, return_params=True)

        f4  = self.layer4(f3)
        out = self.gap(f4).flatten(1)
        logits = self.fc(out)

        if return_film_params:
            alphas = [a for a in [alpha2, alpha3] if a is not None]
            return logits, type_logits, sev_raw, d, alphas
        return logits, type_logits, sev_raw, d

    def get_feature_map(self, x):
        x  = self.stem(x)
        f1 = self.layer1(x)
        _, _, d = self.dcm(f1)
        f2 = self.layer2(f1)
        if self.film2: f2 = self.film2(f2, d)
        f3 = self.layer3(f2)
        if self.film3: f3 = self.film3(f3, d)
        return self.gap(self.layer4(f3)).flatten(1)

    def backbone_params(self):
        """Parameters of backbone (stem, layers, fc) — frozen in Stage 2."""
        names = ['stem', 'layer1', 'layer2', 'layer3', 'layer4', 'fc']
        return [p for n, p in self.named_parameters()
                if any(n.startswith(nm) for nm in names)]

    def film_dcm_params(self):
        """Parameters of DCM + FiLM blocks — trained in Stage 2."""
        names = ['dcm', 'film2', 'film3']
        return [p for n, p in self.named_parameters()
                if any(n.startswith(nm) for nm in names)]


# ---------------------------------------------------------------------------
# MODEL 4: DCCRResNet50_NoDCM (unconditional fixed embedding)
# ---------------------------------------------------------------------------
class DCCRResNet50_NoDCM(nn.Module):
    def __init__(self, num_classes: int = 43, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        self.stem   = nn.Sequential(backbone.conv1, backbone.bn1,
                                     backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.gap    = nn.AdaptiveAvgPool2d(1)
        self.fc     = nn.Linear(2048, num_classes)
        self.fixed_d = nn.Parameter(torch.zeros(1, 32))
        self.film2  = FiLMBlock(512)
        self.film3  = FiLMBlock(1024)

    def forward(self, x, oracle_deg_type=None, oracle_sev=None,
                return_film_params=False):
        B = x.size(0)
        x  = self.stem(x); f1 = self.layer1(x)
        d  = self.fixed_d.expand(B, -1)
        f2 = self.film2(self.layer2(f1), d)
        f3 = self.film3(self.layer3(f2), d)
        logits = self.fc(self.gap(self.layer4(f3)).flatten(1))
        return logits, None, None, d

    def get_feature_map(self, x):
        B = x.size(0); d = self.fixed_d.expand(B, -1)
        x = self.stem(x); f1 = self.layer1(x)
        f2 = self.film2(self.layer2(f1), d)
        f3 = self.film3(self.layer3(f2), d)
        return self.gap(self.layer4(f3)).flatten(1)


# ---------------------------------------------------------------------------
# MODEL 5: DCCRResNet50_NoDCCR (DCM only, no FiLM)
# ---------------------------------------------------------------------------
class DCCRResNet50_NoDCCR(nn.Module):
    def __init__(self, num_classes: int = 43, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        self.stem   = nn.Sequential(backbone.conv1, backbone.bn1,
                                     backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.gap    = nn.AdaptiveAvgPool2d(1)
        self.fc     = nn.Linear(2048, num_classes)
        self.dcm    = DegradationClassificationModule(embed_dim=32)

    def forward(self, x, oracle_deg_type=None, oracle_sev=None,
                return_film_params=False):
        x  = self.stem(x); f1 = self.layer1(x)
        type_logits, sev_raw, d = self.dcm(f1)
        f4 = self.layer4(self.layer3(self.layer2(f1)))
        logits = self.fc(self.gap(f4).flatten(1))
        return logits, type_logits, sev_raw, d

    def get_feature_map(self, x):
        x = self.stem(x); f1 = self.layer1(x)
        return self.gap(self.layer4(self.layer3(self.layer2(f1)))).flatten(1)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_model(model_name: str, num_classes: int = 43,
                pretrained: bool = True) -> nn.Module:
    if model_name in ('baseline_clean', 'baseline_augmix', 'baseline_augmax'):
        return ResNet50Baseline(num_classes, pretrained)
    elif model_name == 'se_resnet50_augmix':
        return SEResNet50(num_classes, pretrained)
    elif model_name == 'dcm_only':
        return DCCRResNet50_NoDCCR(num_classes, pretrained)
    elif model_name in ('dccr_proposed', 'dccr_proposed_stage1',
                        'dccr_proposed_stage2', 'dccr_proposed_stage3',
                        'dccr_no_dcl'):
        return DCCRResNet50(num_classes, pretrained, film_stages=['layer2', 'layer3'])
    elif model_name == 'dccr_no_dcm':
        return DCCRResNet50_NoDCM(num_classes, pretrained)
    elif model_name == 'dccr_stage2_only':
        return DCCRResNet50(num_classes, pretrained, film_stages=['layer2'])
    elif model_name == 'dccr_stage3_only':
        return DCCRResNet50(num_classes, pretrained, film_stages=['layer3'])
    elif model_name.startswith('dccr_lambda_'):
        return DCCRResNet50(num_classes, pretrained, film_stages=['layer2', 'layer3'])
    else:
        raise ValueError(f"Unknown model name: {model_name}")
