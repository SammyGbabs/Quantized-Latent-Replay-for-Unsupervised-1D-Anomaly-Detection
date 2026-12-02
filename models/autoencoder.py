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

ARCHITECTURE NOTES (2026-12-02 update):
  - padding_mode='reflect' on all conv layers: eliminates edge artifacts
    from zero-padding that otherwise bias mean-pooled latents toward the
    center of the window. [rationale]
  - Final encoder layer is linear (no ReLU before latent output): keeping
    the final ReLU constrained latents to the positive orthant of R^16,
    collapsing ~1/2^16 of the available embedding space after L2-normalization.
    Standard trick in metric learning (FaceNet, ArcFace). [cited: Schroff
    et al. 2015, Deng et al. 2019]
  - encode_for_ncm() returns L2-normalized, mean-pooled latents for the
    NCM discriminator. Reconstruction path still uses raw latents.
    L2 normalization makes Euclidean distance scale-invariant (equivalent
    up to monotonic transform to cosine distance); see FaceNet §3.2. [cited]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1DAutoencoder(nn.Module):
    """
    Two-layer encoder / two-layer decoder 1D conv autoencoder.

    Args:
        in_channels: number of input channels (64 for MIMII, 8 for SKAB).
        hidden_channels: channel count in the intermediate conv layer.
        latent_channels: channel count in the bottleneck / encoder output.
        kernel_size: conv kernel width along the time axis.
        padding_mode: 'reflect' (default) avoids zero-padding edge artifacts
            that bias mean-pooled latents toward the center of the window.
            'zeros' recovers the pre-2026-12-02 behavior.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        latent_channels: int = 16,
        kernel_size: int = 5,
        padding_mode: str = "reflect",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_channels = latent_channels
        self.kernel_size = kernel_size
        self.padding_mode = padding_mode

        padding = kernel_size // 2  # keeps length roughly consistent at stride 1

        # Encoder: final layer is LINEAR (no ReLU) so the latent can take
        # negative values and occupy the full R^latent_channels space.
        # ReLU on the intermediate layer is kept.
        self.encoder = nn.Sequential(
            nn.Conv1d(
                in_channels, hidden_channels,
                kernel_size=kernel_size, stride=2, padding=padding,
                padding_mode=padding_mode,
            ),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                hidden_channels, latent_channels,
                kernel_size=kernel_size, stride=2, padding=padding,
                padding_mode=padding_mode,
            ),
            # ← no ReLU here (removed 2026-12-02): keeps latent linear
        )

        # Decoder: ReLU between the two transpose convs (as before).
        # ConvTranspose1d does not support padding_mode other than 'zeros',
        # which is fine — the crop in forward() handles the remaining
        # 1-off alignment issue.
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(
                latent_channels, hidden_channels,
                kernel_size=kernel_size, stride=2,
                padding=padding, output_padding=0,
            ),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(
                hidden_channels, in_channels,
                kernel_size=kernel_size, stride=2,
                padding=padding, output_padding=0,
            ),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Raw encoder output. Shape: (batch, latent_channels, time // 4)."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L_in = x.shape[-1]
        z = self.encode(x)
        x_hat = self.decode(z)

        # Crop/pad to exactly match input length.
        if x_hat.shape[-1] >= L_in:
            x_hat = x_hat[..., :L_in]
        else:
            pad = L_in - x_hat.shape[-1]
            x_hat = F.pad(x_hat, (0, pad))

        return x_hat

    def encode_for_ncm(self, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Encode an input and return the L2-normalized, mean-pooled latent
        used by the NCM discriminator. Shape: (batch, latent_channels).

        Mean-pooling across the time axis collapses the (latent, time)
        feature map into a fixed-size vector. L2-normalization afterwards
        makes Euclidean distance between two vectors depend only on their
        DIRECTION, not their MAGNITUDE — so clips that differ only in
        overall loudness/energy aren't counted as semantically different.

        This is equivalent (up to a monotonic transform) to cosine distance
        on the raw mean-pooled vectors. See Schroff et al. 2015 (FaceNet)
        §3.2 for the derivation.
        """
        z = self.encode(x)                       # (B, C, T)
        pooled = z.mean(dim=-1)                  # (B, C)
        norm = pooled.norm(dim=-1, keepdim=True)
        return pooled / norm.clamp(min=eps)      # (B, C), unit length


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