import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """17-layer DnCNN-style residual denoiser for grayscale images.

    Predicts the residual (noisy - clean); restoration is noisy - residual.
    """

    def __init__(self, channels=64, depth=17, image_channels=1):
        super().__init__()
        if depth < 3:
            raise ValueError("depth must be at least 3")

        layers = [
            nn.Conv2d(image_channels, channels, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.extend([
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ])
        layers.append(
            nn.Conv2d(channels, image_channels, 3, padding=1, bias=False)
        )
        self.residual_net = nn.Sequential(*layers)

    def forward(self, noisy):
        residual = self.residual_net(noisy)
        denoised = torch.clamp(noisy - residual, 0.0, 1.0)
        return denoised, residual
