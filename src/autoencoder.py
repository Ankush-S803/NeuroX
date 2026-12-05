"""Denoising autoencoder (DAE) used as an "is this a brain MRI?" gate.

Idea:
- Train the network to rebuild CLEAN MRI images from NOISY copies.
- It only ever sees MRIs, so it learns what MRIs look like.
- On a non-MRI image (cat photo, document...) the rebuild is poor,
  so the reconstruction error is high -> we reject the image.

Shapes (grayscale 128x128, values in [-1, 1]):
encoder 1x128x128 -> 32x64x64 -> 64x32x32 -> 128x16x16   (the "bottleneck")
decoder 128x16x16 -> 64x32x32 -> 32x64x64 -> 1x128x128
"""
import torch
import torch.nn as nn


class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),    # stride 2 halves the size
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),  # doubles the size
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Tanh(),  # output in [-1, 1], same range as the input
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def add_noise(x, std=0.2):
    """Gaussian noise; clamp keeps pixels in the valid [-1, 1] range."""
    return (x + std * torch.randn_like(x)).clamp(-1, 1)


@torch.no_grad()
def reconstruction_errors(model, loader, device):
    """Mean squared error per image between the input and its reconstruction.

    The gate uses CLEAN inputs (no noise), exactly like at prediction time.
    """
    model.eval().to(device)
    errors = []
    for x, *_ in loader:
        x = x.to(device)
        err = ((model(x) - x) ** 2).mean(dim=(1, 2, 3))  # one number per image
        errors.append(err.cpu())
    return torch.cat(errors).numpy()
