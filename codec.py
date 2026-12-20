"""Student transform and mean-scale hyperprior for RCKD."""

import torch
from torch import nn
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.models import CompressionModel


def quantize_ste(x):
    """Straight-Through Estimator for quantization"""
    return (torch.round(x) - x).detach() + x


class CheapCS1(nn.Module):

    def __init__(self, in_ch, out_ch):
        super().__init__()
        # 1. Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch // 4, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_ch // 4, in_ch, bias=False),
            nn.Sigmoid(),
        )
        # 2. Spatial Attention
        self.spatial = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 4, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Channel attention
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        x_channel = x * y

        # Spatial attention
        mask = self.spatial(x_channel)
        out = x_channel * mask
        return out + x  # Residual connection


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return out + identity


class ScaleHyperpriorsAutoEncoder(CompressionModel):
    def __init__(self, N, M, **kwargs):
        super().__init__(**kwargs)
        self.entropy_bottleneck = EntropyBottleneck(N)
        self.N = int(N)
        self.M = int(M)

        # Encoder
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(12, 128, kernel_size=1, stride=1, padding=0),
            ResidualBlock(128, 128),
            ResidualBlock(128, 128),
            ResidualBlock(128, 128),  # idx 4
            nn.PixelUnshuffle(2),
            nn.Conv2d(128 * 4, 192, kernel_size=1, stride=1, padding=0),
            ResidualBlock(192, 192),
            ResidualBlock(192, 192),
            ResidualBlock(192, 192),
            CheapCS1(192, 192),  # idx 10
            nn.PixelUnshuffle(2),
            nn.Conv2d(192 * 4, 256, kernel_size=1, stride=1, padding=0),
            ResidualBlock(256, 256),
            ResidualBlock(256, 256),
            ResidualBlock(256, 256),
            CheapCS1(256, 256),  # idx 16
            nn.PixelUnshuffle(2),
            nn.Conv2d(256 * 4, M, kernel_size=1, stride=1, padding=0),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(M, 256 * 4, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(2),
            CheapCS1(256, 256),
            ResidualBlock(256, 256),
            ResidualBlock(256, 256),
            ResidualBlock(256, 256),
            nn.Conv2d(256, 192 * 4, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(2),
            CheapCS1(192, 192),
            ResidualBlock(192, 192),
            ResidualBlock(192, 192),
            ResidualBlock(192, 192),
            nn.Conv2d(192, 128 * 4, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 128),
            ResidualBlock(128, 128),
            nn.Conv2d(128, 12, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(2),
        )

        # HyperEncoder
        self.hyperencoder = nn.Sequential(
            ResidualBlock(M, N),
            nn.LeakyReLU(inplace=True),
            ResidualBlock(N, N),
            nn.LeakyReLU(inplace=True),
            nn.PixelUnshuffle(2),
            nn.Conv2d(N * 4, N, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(inplace=True),
            ResidualBlock(N, N),
            nn.LeakyReLU(inplace=True),
            nn.PixelUnshuffle(2),
            nn.Conv2d(N * 4, N, kernel_size=1, stride=1, padding=0),
        )

        # HyperDecoder
        self.hyperdecoder = nn.Sequential(
            ResidualBlock(N, N),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(N, N * 4, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(2),
            nn.LeakyReLU(inplace=True),
            ResidualBlock(N, N),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(N, N * 4, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(2),
            nn.LeakyReLU(inplace=True),
            ResidualBlock(N, M * 2),
        )
        self.gaussian_conditional = GaussianConditional(None)

    def forward(self, x):
        features_list = []
        feat = x
        for i, layer in enumerate(self.encoder):
            feat = layer(feat)
            if i in (4, 10, 16):
                features_list.append(feat)

        y = feat

        z = self.hyperencoder(y)

        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_tmp = z - z_offset
        z_hat = quantize_ste(z_tmp) + z_offset

        gaussian_params = self.hyperdecoder(z_hat)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)

        _, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)

        y_hat = quantize_ste(y - means_hat) + means_hat

        x_hat = self.decoder(y_hat)
        x_hat = x_hat.clamp(0.0, 1.0)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "y": y,
            "y_hat": y_hat,
            "scale": scales_hat,
            "mean": means_hat,
            "z": z,
            "student_features": features_list,
        }

    def compress(self, x):
        y = self.encoder(x)

        z = self.hyperencoder(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        gaussian_params = self.hyperdecoder(z_hat)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)

        indexes = self.gaussian_conditional.build_indexes(scales_hat)

        y_strings = self.gaussian_conditional.compress(y, indexes, means=means_hat)
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)

        gaussian_params = self.hyperdecoder(z_hat)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)

        indexes = self.gaussian_conditional.build_indexes(scales_hat)

        y_hat = self.gaussian_conditional.decompress(strings[0], indexes, means=means_hat)

        x_hat = self.decoder(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


def read_weights(path, student=False):
    """Accept raw weights, saved state_dicts and data-parallel checkpoints."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
        if not k.endswith((".total_ops", ".total_params", "total_ops", "total_params"))
    }
    if student and any(k.startswith("student.") for k in state):
        state = {
            k.removeprefix("student."): v for k, v in state.items() if k.startswith("student.")
        }
    for name, tensor in state.items():
        if not torch.is_tensor(tensor) or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    return state, checkpoint.get("lambda")
