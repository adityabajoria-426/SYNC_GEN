import torch
from torch import nn


class CVAE(nn.Module):
    """Conditional VAE for 32x32 RGB images with class conditioning.

    Bigger than V1's VAE (deeper channels + BatchNorm) so it can absorb the full
    CIFAR-10 training set. The class label is embedded to a small vector and
    concatenated to both the encoder head and the decoder input, so generation
    is class-aware.
    """

    def __init__(self, latent_dim: int = 128, num_classes: int = 10, embed_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        self.label_embed = nn.Embedding(num_classes, embed_dim)

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
        )
        self._enc_dim = 256 * 4 * 4

        self.mu = nn.Linear(self._enc_dim + embed_dim, latent_dim)
        self.logvar = nn.Linear(self._enc_dim + embed_dim, latent_dim)

        self.decoder_input = nn.Linear(latent_dim + embed_dim, self._enc_dim)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (256, 4, 4)),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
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
