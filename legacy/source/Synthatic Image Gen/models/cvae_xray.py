"""Conditional VAE for 1-channel 128x128 chest X-rays, class-conditioned on
NORMAL vs PNEUMONIA.

Deeper than the CIFAR CVAE (one extra down/up block) because the images are
4x larger. Latent default 128; label is embedded and concatenated at both the
encoder head and the decoder input.
"""

import torch
from torch import nn


class CVAEXRay(nn.Module):
    def __init__(
        self,
        image_size: int = 128,
        latent_dim: int = 128,
        num_classes: int = 2,
        embed_dim: int = 16,
        base_channels: int = 32,
    ):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError("image_size must be divisible by 16")
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        c1, c2, c3, c4 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )
        self._bottleneck_hw = image_size // 16
        self._bottleneck_dim = c4 * self._bottleneck_hw * self._bottleneck_hw

        self.label_embed = nn.Embedding(num_classes, embed_dim)

        # Encoder: 128 -> 64 -> 32 -> 16 -> 8 (4 stride-2 convs)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
        )

        self.mu = nn.Linear(self._bottleneck_dim + embed_dim, latent_dim)
        self.logvar = nn.Linear(self._bottleneck_dim + embed_dim, latent_dim)

        self.decoder_input = nn.Linear(latent_dim + embed_dim, self._bottleneck_dim)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (c4, self._bottleneck_hw, self._bottleneck_hw)),
            nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c1, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x, y):
        features = self.encoder(x)
        embed = self.label_embed(y)
        joined = torch.cat([features, embed], dim=1)
        return self.mu(joined), self.logvar(joined)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, y):
        embed = self.label_embed(y)
        joined = torch.cat([z, embed], dim=1)
        return self.decoder(self.decoder_input(joined))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z, y)
        return reconstruction, mu, logvar
