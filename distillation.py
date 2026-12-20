"""Training-only projectors and teacher-guided dual-path distillation."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import resize


class EMA(nn.Module):

    def __init__(self, channels, factor=8):
        super(EMA, self).__init__()
        self.groups = factor
        assert channels % self.groups == 0
        self.softmax = nn.Softmax(dim=-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)

        group_channels = channels // self.groups
        self.conv1x1 = nn.Conv2d(group_channels, group_channels, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(group_channels, group_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()

        group_x = x.reshape(b * self.groups, -1, h, w)  # [B*G, C//G, H, W]

        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)

        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)

        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)

        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)

        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(
            b * self.groups, 1, h, w
        )
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


class Projector(nn.Module):

    def __init__(self, in_ch, out_ch, expand_ratio=2):
        super().__init__()

        hidden_dim = int(out_ch * expand_ratio)

        self.align = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )

        self.block = nn.Sequential(
            nn.Conv2d(out_ch, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            EMA(hidden_dim, factor=8),
            nn.Conv2d(hidden_dim, out_ch, 1, bias=False),
        )

    def forward(self, x):
        x_aligned = self.align(x)
        x_enhanced = self.block(x_aligned)
        return x_aligned + x_enhanced


def kd_weight(epoch, epochs=100):
    """Zero-based epochs. A one-epoch smoke run starts with full guidance."""
    return (1 + math.cos(math.pi * epoch / max(epochs - 1, 1))) / 2


class DualPathLoss(nn.Module):
    def __init__(self, d=16, ratio=0.5):
        super().__init__()
        if d < 2 or not 0 < ratio <= 1:
            raise ValueError("Expected d >= 2 and 0 < ratio <= 1")
        self.d, self.ratio = d, ratio
        self.log_temp = nn.Parameter(torch.tensor(math.log(4.0)))
        pairs = torch.triu_indices(d, d, offset=1)
        p, q = pairs.float() + 1  # one-based ranks in the paper
        weights = 2 * torch.exp(-0.0025 * (p + q)) / ((p - q).abs() + 1.5)
        self.register_buffer("pairs", pairs)
        self.register_buffer("weights", weights / weights.sum())

    @property
    def temperature(self):
        return self.log_temp.clamp(math.log(0.1), math.log(10.0)).exp()

    @torch.no_grad()
    def support(self, teacher):
        # Rank positions first, then rank channels once per image over that support.
        energy = teacher.flatten(2).square()
        k = int(self.ratio * energy.size(2))
        if k < 1 or self.d > energy.size(1):
            raise ValueError("Teacher grid or channel dimension too small")
        positions = energy.sum(1).topk(k, dim=1).indices
        scores = energy.gather(2, positions[:, None].expand(-1, energy.size(1), -1)).sum(2)
        channels = scores.topk(self.d, dim=1, sorted=True).indices
        return positions, channels

    def log_pairs(self, feature, support, temperature):
        positions, channels = support
        batch = torch.arange(feature.size(0), device=feature.device)
        values = feature.flatten(2)[
            batch[:, None, None], channels[:, None, :], positions[:, :, None]
        ]
        # [image, selected position, unordered pair, two logits]
        logits = values[..., self.pairs.T]
        return F.log_softmax(logits / temperature, dim=-1)

    def forward(self, student, teacher, support):
        if student.shape != teacher.shape:
            raise ValueError("Student and teacher features must have identical shapes")
        t = self.temperature
        log_s = self.log_pairs(student, support, t)
        log_t = self.log_pairs(teacher, support, t)
        # Keep both paths differentiable w.r.t. the shared log-temperature.
        kl = (log_t.exp() * (log_t - log_s)).sum(-1)
        local = t.square() * (kl * self.weights).sum(-1).mean()
        return 10 * local + F.smooth_l1_loss(student, teacher, beta=1.0)


class RCKD(nn.Module):
    def __init__(self, student, teacher):
        super().__init__()
        self.student = student
        self.teacher = teacher.requires_grad_(False).eval()
        self.projectors = nn.ModuleList(Projector(c, 320) for c in (128, 192, 256))
        self.dpd = DualPathLoss()

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, x, lmbda, beta):
        with torch.no_grad():
            out = self.teacher(x)
            target = out.get("para", {}).get("y", out.get("y"))
            if target is None or target.ndim != 4 or target.shape[:2] != (len(x), 320):
                raise ValueError("DCAE must return a [B,320,H,W] main latent in para.y or y")
            support = self.dpd.support(target)

        out = self.student(x)
        pixels = len(x) * x.size(-2) * x.size(-1)
        rate = sum(-v.log2().sum() for v in out["likelihoods"].values()) / pixels
        rd = rate + lmbda * 255**2 * F.mse_loss(out["x_hat"], x)
        kd = x.new_zeros(())
        for proj, feature in zip(self.projectors, out["student_features"], strict=True):
            aligned = resize(proj(feature), list(target.shape[-2:]), antialias=True)
            kd = kd + self.dpd(aligned, target, support)
        return rd + beta * kd, rd.detach(), kd.detach()
