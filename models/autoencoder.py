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


# -------------------------------------------------------------------
# Input-proxy helpers (added 2026-12-07 for QLR adaptation loss)
# -------------------------------------------------------------------
# A "proxy" is a low-resolution version of the input x, stored in the
# replay buffer alongside the quantized latent z. At adaptation time,
# the proxy serves as the reconstruction target for the decoder:
#     loss = MSE( decoder(z), upsample(proxy) )
#
# Without a proxy, the QLR adaptation loss collapses to the roundtrip-
# consistency form MSE(encoder(decoder(z)), z), which is a no-op at
# the pretrained AE's fixed point (see research log §3, 2026-12-03).
# The proxy gives the decoder a real reconstruction target so it can
# learn to produce outputs for new regimes it hasn't seen.
#
# Proxy shape is a hyperparameter:
#   MIMII default: (16, 39)  — 1/4 mel bins, 1/8 time frames
#   SKAB default:  (8, 32)   — all 8 sensor channels, 1/8 time
# Rationale: coarse enough to be cheap in memory, fine enough to retain
# band-level / sensor-level structure that distinguishes regimes. See
# research log §3 (2026-12-06 / 2026-12-07) for the shape discussion.


def downsample_to_proxy(x: torch.Tensor, proxy_shape) -> torch.Tensor:
    """
    Downsample an input x to the proxy shape via adaptive average pooling.

    Args:
        x: input tensor of shape (B, C, L) or (C, L) — dataset-agnostic.
           For MIMII: (B, 64, 313) log-mel.
           For SKAB:  (B, 8, 256) sensor windows.
        proxy_shape: target (C_proxy, L_proxy). Both axes are jointly
            pooled via adaptive_avg_pool2d, so any output shape is valid.

    Returns:
        Proxy tensor of shape (B, C_proxy, L_proxy) or (C_proxy, L_proxy),
        same dtype and device as x.
    """
    squeeze_batch = (x.dim() == 2)
    if squeeze_batch:
        x = x.unsqueeze(0)

    C_out, L_out = proxy_shape

    # Trick: treat (C, L) as (H, W) of a single-channel 2D image so one
    # adaptive_avg_pool2d call handles both axes.
    x_4d = x.unsqueeze(1)                                           # (B, 1, C, L)
    pooled = F.adaptive_avg_pool2d(x_4d, (C_out, L_out))            # (B, 1, C_out, L_out)
    out = pooled.squeeze(1)                                         # (B, C_out, L_out)

    if squeeze_batch:
        out = out.squeeze(0)
    return out


def upsample_from_proxy(proxy: torch.Tensor, full_shape) -> torch.Tensor:
    """
    Upsample a stored proxy back to the full input shape for use as the
    reconstruction target during adaptation.

    Args:
        proxy: (B, C_proxy, L_proxy) or (C_proxy, L_proxy).
        full_shape: target (C_full, L_full) matching the autoencoder's input.

    Returns:
        Upsampled tensor at the full shape, bilinearly interpolated.
        Values outside the proxy's support are extrapolated smoothly, which
        is fine for the adaptation loss (a soft target, not a hard label).
    """
    squeeze_batch = (proxy.dim() == 2)
    if squeeze_batch:
        proxy = proxy.unsqueeze(0)

    C_full, L_full = full_shape

    # Same (B, 1, C, L) trick to let one interpolate call handle both axes.
    p_4d = proxy.unsqueeze(1)                                       # (B, 1, C_p, L_p)
    up = F.interpolate(p_4d, size=(C_full, L_full), mode="bilinear",
                       align_corners=False)                         # (B, 1, C_full, L_full)
    out = up.squeeze(1)                                             # (B, C_full, L_full)

    if squeeze_batch:
        out = out.squeeze(0)
    return out


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def memory_footprint_bytes(model: nn.Module) -> int:
    """
    Approximate FP32 memory footprint of the model's parameters in bytes.
    Useful for the 256 KB SRAM budget check later.
    """
    return 4 * count_parameters(model)