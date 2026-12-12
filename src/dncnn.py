import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """
    DnCNN-style residual denoiser for single-channel images.

    The network predicts the corruption residual (noisy - clean).
    The restored image is computed as noisy - predicted_residual.

    The 17-layer configuration follows the common grayscale DnCNN-S layout:
    Conv+ReLU, 15 x (Conv+BatchNorm+ReLU), final Conv.
    """

    def __init__(self, channels=64, depth=17, image_channels=1):
        super().__init__()
        if depth < 3:
            raise ValueError("DnCNN depth must be at least 3.")

        layers = [
            nn.Conv2d(image_channels, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]

        for _ in range(depth - 2):
            layers.extend([
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ])

        layers.append(
            nn.Conv2d(channels, image_channels, kernel_size=3, padding=1, bias=False)
        )
        self.residual_net = nn.Sequential(*layers)

    def forward(self, noisy):
        predicted_residual = self.residual_net(noisy)
        denoised = torch.clamp(noisy - predicted_residual, 0.0, 1.0)
        return denoised, predicted_residual
