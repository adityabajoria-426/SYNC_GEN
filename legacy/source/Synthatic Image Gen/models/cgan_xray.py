"""Conditional DCGAN for 1-channel 128x128 chest X-rays.

Generator: noise + class embedding -> 128x128 grayscale image.
Discriminator: image + class embedding (broadcast to a feature map) -> real/fake score.

Trained with standard BCE adversarial loss, label smoothing on the real side.
"""

import torch
from torch import nn


class CGANGenerator(nn.Module):
    def __init__(
        self,
        image_size: int = 128,
        noise_dim: int = 100,
        num_classes: int = 2,
        embed_dim: int = 16,
        base_channels: int = 64,
    ):
        super().__init__()
        if image_size != 128:
            raise ValueError("CGANGenerator is wired for 128x128 output.")
        self.noise_dim = noise_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        self.label_embed = nn.Embedding(num_classes, embed_dim)

        # 100 (+embed) -> 4x4 feature map, then 5 transpose-conv blocks: 4 -> 8 -> 16 -> 32 -> 64 -> 128
        c = base_channels
        self.project = nn.Linear(noise_dim + embed_dim, c * 8 * 4 * 4)
        self.main = nn.Sequential(
            nn.BatchNorm2d(c * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(c * 8, c * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(True),
            nn.ConvTranspose2d(c, c // 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c // 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(c // 2, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # output in [-1, 1]; converted to [0, 1] in training/sampling
        )

    def forward(self, z, y):
        embed = self.label_embed(y)
        joined = torch.cat([z, embed], dim=1)
        feat = self.project(joined).view(z.size(0), -1, 4, 4)
        return self.main(feat)

    @torch.no_grad()
    def sample(self, n: int, class_idx: int, device):
        z = torch.randn(n, self.noise_dim, device=device)
        y = torch.full((n,), class_idx, dtype=torch.long, device=device)
        out = self.forward(z, y)
        return (out + 1.0) / 2.0  # back to [0, 1]


class CGANDiscriminator(nn.Module):
    def __init__(
        self,
        image_size: int = 128,
        num_classes: int = 2,
        embed_dim: int = 16,
        base_channels: int = 64,
    ):
        super().__init__()
        if image_size != 128:
            raise ValueError("CGANDiscriminator is wired for 128x128 input.")
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        # The label is projected to a HxW feature map and concatenated as an extra channel.
        self.label_embed = nn.Embedding(num_classes, image_size * image_size)
        self.image_size = image_size

        c = base_channels
        # Input channels: 1 image + 1 label map
        self.net = nn.Sequential(
            nn.Conv2d(2, c, 4, 2, 1),                       # 128 -> 64
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, 4, 2, 1),                   # 64 -> 32
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, 4, 2, 1),               # 32 -> 16
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 4, c * 8, 4, 2, 1),               # 16 -> 8
            nn.BatchNorm2d(c * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 8, 1, 8, 1, 0),                   # 8 -> 1
        )

    def forward(self, x, y):
        label_map = self.label_embed(y).view(x.size(0), 1, self.image_size, self.image_size)
        joined = torch.cat([x, label_map], dim=1)
        return self.net(joined).view(x.size(0))
