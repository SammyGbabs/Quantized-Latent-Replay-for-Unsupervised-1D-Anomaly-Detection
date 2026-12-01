# models/autoencoder.py
"""
1D convolutional autoencoder backbone for the QLR-1D project.

Deliberately small: the final goal is to fit the full system
(encoder + decoder + quantized replay buffer + NCM discriminator)
into a 256 KB Cortex-M4/M7 SRAM budget, so the backbone has to be
modest even at full FP32 precision.

Shape contract:
    input  x:     (batch, in_channels, length)
    encoded z:    (batch, latent_channels, length // 4)   # 2 stride-2 convs
    decoded x_hat: same shape as input (output cropped to L_in)

In_channels is dataset-dependent:
    MIMII: 64 (mel bins as channels)
    SKAB:  8  (sensor columns as channels)
"""

import torch
import torch.nn as nn


class Conv1DAutoencoder(nn.Module):
    """
    Two-layer encoder / two-layer decoder 1D conv autoencoder.

    Args:
        in_channels: number of input channels (64 for MIMII, 8 for SKAB).
        hidden_channels: channel count in the intermediate conv layer.
        latent_channels: channel count in the bottleneck / encoder output.
        kernel_size: conv kernel width along the time axis.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        latent_channels: int = 16,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_channels = latent_channels
        self.kernel_size = kernel_size

        padding = kernel_size // 2  # keeps length roughly consistent at stride 1

        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels,
                      kernel_size=kernel_size, stride=2, padding=padding),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, latent_channels,
                      kernel_size=kernel_size, stride=2, padding=padding),
            nn.ReLU(inplace=True),
        )

        # output_padding=0 keeps stride math honest; any remaining 1-off is
        # handled by cropping in forward().
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_channels, hidden_channels,
                               kernel_size=kernel_size, stride=2,
                               padding=padding, output_padding=0),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(hidden_channels, in_channels,
                               kernel_size=kernel_size, stride=2,
                               padding=padding, output_padding=0),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L_in = x.shape[-1]
        z = self.encode(x)
        x_hat = self.decode(z)

        # Crop/pad to exactly match input length.
        # Crop handles the common case (decoder produced ±1 extra samples);
        # pad is defensive and shouldn't fire in practice.
        if x_hat.shape[-1] >= L_in:
            x_hat = x_hat[..., :L_in]
        else:
            pad = L_in - x_hat.shape[-1]
            x_hat = torch.nn.functional.pad(x_hat, (0, pad))

        return x_hat


def reconstruction_error(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """Per-sample MSE, shape (batch,). Used as the anomaly score."""
    return ((x - x_hat) ** 2).flatten(1).mean(dim=1)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def memory_footprint_bytes(model: nn.Module) -> int:
    """
    Approximate FP32 memory footprint of the model's parameters in bytes.
    Useful for the 256 KB SRAM budget check later.
    """
    return 4 * count_parameters(model)