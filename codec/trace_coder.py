"""
codec/trace_coder.py
====================
Learned trace coder using a self-contained Scale Hyperprior model
(Ballé et al., 2018) implemented in pure PyTorch.

This replaces the CompressAI dependency, which is incompatible with
numpy >= 2.0 / Python 3.13.

Key design points (from the paper, Section IV-C):
  - Each lead is rendered as a trace-only strip (trace on white bg)
  - The hyperprior's entropy model codes the empty background almost for
    free, so bits concentrate on the waveform line.
  - The loss is trace-weighted: pixels on/near the trace mask get weight
    α, background pixels get weight 1 (Eq. 3-4).
  - Several λ values provide coarse rate control.
"""

import os
import sys
import io
import math
import struct
import zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import trace_coder_cfg, TraceCoderConfig


# ═══════════════════════════════════════════════════════════════════════
#  Building blocks
# ═══════════════════════════════════════════════════════════════════════

def conv(in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 2):
    """Down-sampling conv used in analysis transforms."""
    return nn.Conv2d(
        in_ch, out_ch, kernel_size,
        stride=stride, padding=kernel_size // 2,
    )


def deconv(in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 2):
    """Up-sampling transposed conv used in synthesis transforms."""
    return nn.ConvTranspose2d(
        in_ch, out_ch, kernel_size,
        stride=stride, padding=kernel_size // 2,
        output_padding=stride - 1,
    )


class ResBlock(nn.Module):
    """Simple residual block with two 3×3 convolutions."""
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


# ═══════════════════════════════════════════════════════════════════════
#  Scale Hyperprior Model  (Ballé et al., 2018)
# ═══════════════════════════════════════════════════════════════════════

class AnalysisTransform(nn.Module):
    """ga: image x → latent y.  4× down-sampling (stride 2 twice + 2 more)."""
    def __init__(self, in_ch: int = 3, M: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            conv(in_ch, M // 2, 5, 2),    # /2
            nn.LeakyReLU(0.2, inplace=True),
            conv(M // 2, M, 5, 2),         # /4
            nn.LeakyReLU(0.2, inplace=True),
            conv(M, M, 5, 2),              # /8
            nn.LeakyReLU(0.2, inplace=True),
            conv(M, M, 5, 2),              # /16
        )

    def forward(self, x):
        return self.net(x)


class SynthesisTransform(nn.Module):
    """gs: latent ŷ → reconstructed x̂.  4× up-sampling."""
    def __init__(self, out_ch: int = 3, M: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            deconv(M, M, 5, 2),            # ×2
            nn.LeakyReLU(0.2, inplace=True),
            deconv(M, M, 5, 2),            # ×4
            nn.LeakyReLU(0.2, inplace=True),
            deconv(M, M // 2, 5, 2),       # ×8
            nn.LeakyReLU(0.2, inplace=True),
            deconv(M // 2, out_ch, 5, 2),  # ×16
        )

    def forward(self, x):
        return self.net(x)


class HyperAnalysis(nn.Module):
    """ha: latent y → hyper-latent z."""
    def __init__(self, M: int = 128, N: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            conv(M, N, 3, 1),    # no down-sample
            nn.LeakyReLU(0.2, inplace=True),
            conv(N, N, 5, 2),    # /2
            nn.LeakyReLU(0.2, inplace=True),
            conv(N, N, 5, 2),    # /4
        )

    def forward(self, x):
        return self.net(x)


class HyperSynthesis(nn.Module):
    """hs: quantised ẑ → predicted scales σ for each element of y."""
    def __init__(self, M: int = 128, N: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            deconv(N, M, 5, 2),  # ×2
            nn.LeakyReLU(0.2, inplace=True),
            deconv(M, M, 5, 2),  # ×4
            nn.LeakyReLU(0.2, inplace=True),
            conv(M, M, 3, 1),    # same spatial
            nn.Softplus(),        # scales must be positive
        )

    def forward(self, x):
        return self.net(x)


class ScaleHyperprior(nn.Module):
    """
    Self-contained Scale Hyperprior codec (Ballé et al., 2018).

    During training, quantisation is approximated by additive uniform noise.
    During inference / compression, hard rounding is used.

    Parameters
    ----------
    M : int   – number of latent channels
    N : int   – number of hyper-latent channels
    in_ch : int – input image channels (3 for RGB)
    """

    def __init__(self, in_ch: int = 3, M: int = 128, N: int = 128):
        super().__init__()
        self.M = M
        self.N = N

        self.ga = AnalysisTransform(in_ch, M)
        self.gs = SynthesisTransform(in_ch, M)
        self.ha = HyperAnalysis(M, N)
        self.hs = HyperSynthesis(M, N)

    # ── quantisation helpers ──────────────────────────────────────────

    @staticmethod
    def _add_noise(x: torch.Tensor) -> torch.Tensor:
        """Training proxy: uniform noise in [-0.5, 0.5)."""
        return x + torch.empty_like(x).uniform_(-0.5, 0.5)

    @staticmethod
    def _quantise(x: torch.Tensor) -> torch.Tensor:
        """Inference: hard round."""
        return torch.round(x)

    # ── rate estimation ───────────────────────────────────────────────

    @staticmethod
    def _rate_gaussian(y_noisy: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """
        Estimate bits for y under a zero-mean Gaussian with std sigma,
        convolved with U(-0.5, 0.5).
        Approximation: -log2 P  ≈  0.5·log2(2πe·σ²) + 0.5·log2(1 + 1/(12σ²))
        which simplifies, but we use the tighter formula:
            P(y) ≈ Φ((y+0.5)/σ) - Φ((y-0.5)/σ)
        """
        sigma = sigma.clamp(min=0.11)  # numerical guard
        upper = torch.distributions.Normal(0, 1).cdf((y_noisy + 0.5) / sigma)
        lower = torch.distributions.Normal(0, 1).cdf((y_noisy - 0.5) / sigma)
        likelihood = (upper - lower).clamp(min=1e-10)
        return -torch.log2(likelihood)

    @staticmethod
    def _rate_factorised(z_noisy: torch.Tensor) -> torch.Tensor:
        """
        Simple rate estimate for z using a unit-variance Gaussian prior.
        """
        sigma = torch.ones_like(z_noisy)
        return ScaleHyperprior._rate_gaussian(z_noisy, sigma)

    # ── forward (training) ────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training.

        Returns dict with: x_hat, y_bits, z_bits
        """
        y = self.ga(x)
        z = self.ha(y)

        # Quantise with noise (training)
        z_noisy = self._add_noise(z)
        y_noisy = self._add_noise(y)

        # Predict per-element scale for y from decoded z
        sigma = self.hs(z_noisy)

        # Make sigma the same spatial size as y_noisy
        sigma = self._match_size(sigma, y_noisy)

        # Reconstruct
        x_hat = self.gs(y_noisy)
        x_hat = self._match_size(x_hat, x)

        # Rate in bits per pixel
        n_pixels = x.shape[0] * x.shape[2] * x.shape[3]
        y_bits = self._rate_gaussian(y_noisy, sigma).sum() / n_pixels
        z_bits = self._rate_factorised(z_noisy).sum() / n_pixels

        return {
            "x_hat": x_hat,
            "y_bits": y_bits,
            "z_bits": z_bits,
        }

    # ── compress / decompress (inference) ─────────────────────────────

    def compress(self, x: torch.Tensor) -> Dict:
        """
        Compress an image tensor to quantised latents.

        Returns dict with: y_q, z_q, shape_y, shape_z, original_shape
        """
        y = self.ga(x)
        z = self.ha(y)

        z_q = self._quantise(z)
        sigma = self.hs(z_q)
        sigma = self._match_size(sigma, y)

        y_q = self._quantise(y)

        return {
            "y_q": y_q,
            "z_q": z_q,
            "shape_y": y.shape[2:],
            "shape_z": z.shape[2:],
            "original_shape": x.shape[2:],
        }

    def decompress(self, y_q: torch.Tensor, z_q: torch.Tensor,
                   original_shape: Tuple[int, int]) -> torch.Tensor:
        """Decompress from quantised latents."""
        sigma = self.hs(z_q)
        sigma = self._match_size(sigma, y_q)
        x_hat = self.gs(y_q)

        # Crop to original size
        h, w = original_shape
        x_hat = x_hat[:, :, :h, :w]
        return x_hat.clamp(0, 1)

    @staticmethod
    def _match_size(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Crop or pad tensor a to match b's spatial dimensions."""
        _, _, ha, wa = a.shape
        _, _, hb, wb = b.shape
        if ha >= hb and wa >= wb:
            return a[:, :, :hb, :wb]
        # Pad if needed
        pad_h = max(0, hb - ha)
        pad_w = max(0, wb - wa)
        if pad_h > 0 or pad_w > 0:
            a = F.pad(a, (0, pad_w, 0, pad_h), mode="replicate")
        return a[:, :, :hb, :wb]


# ═══════════════════════════════════════════════════════════════════════
#  TraceCoder wrapper  (same API as before, but no CompressAI)
# ═══════════════════════════════════════════════════════════════════════

class TraceCoder(nn.Module):
    """
    Wrapper around our ScaleHyperprior for trace coding
    with a trace-weighted rate-distortion loss.
    """

    def __init__(self, cfg: TraceCoderConfig = trace_coder_cfg, quality: int = 1):
        super().__init__()
        self.cfg = cfg

        # Quality 1-8 maps to different channel widths
        M_table = {1: 64, 2: 96, 3: 128, 4: 128, 5: 192, 6: 192, 7: 256, 8: 256}
        M = M_table.get(quality, 128)
        N = M  # same for hyper-latent

        self.model = ScaleHyperprior(in_ch=3, M=M, N=N)
        self.quality = quality

    def forward(self, x: torch.Tensor) -> Dict:
        return self.model(x)

    def compute_loss(
        self,
        x: torch.Tensor,
        weight_map: torch.Tensor,
        lmbda: float,
    ) -> Dict:
        """
        Compute the trace-weighted rate-distortion loss (Eq. 3).

        L = R(ŷ) + R(ẑ) + λ · (1/N) Σ_p w(p)·(x_p − x̂_p)²

        Parameters
        ----------
        x : (B, 3, H, W) — input trace strip in [0, 1]
        weight_map : (B, 1, H, W) — per-pixel weights
        lmbda : float — rate-distortion trade-off
        """
        output = self.model(x)
        x_hat = output["x_hat"]
        rate = output["y_bits"] + output["z_bits"]

        # Weighted MSE
        mse_per_pixel = (x - x_hat) ** 2                     # (B, 3, H, W)
        mse_per_pixel = mse_per_pixel.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        weighted_mse = (weight_map * mse_per_pixel).mean()
        plain_mse = mse_per_pixel.mean()

        total = rate + lmbda * weighted_mse

        return {
            "total": total,
            "rate": rate,
            "distortion": weighted_mse,
            "mse": plain_mse,
            "x_hat": x_hat,
            "bpp": rate,
        }


# ═══════════════════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════════════════

class TraceStripDataset(Dataset):
    """
    Dataset of trace-only strips for training the learned codec.
    Each item: (trace_strip_tensor, weight_map_tensor).
    """

    def __init__(
        self,
        image_dir: str,
        record_ids: List[str],
        patch_size: int = 256,
        alpha: float = 10.0,
        rho: int = 3,
        augment: bool = True,
    ):
        self.image_dir = image_dir
        self.patch_size = patch_size
        self.alpha = alpha
        self.rho = rho
        self.augment = augment

        self.strips = []
        for rid in record_ids:
            trace_path = os.path.join(image_dir, f"{rid}_trace.png")
            mask_path = os.path.join(image_dir, f"{rid}_mask.png")
            if os.path.exists(trace_path) and os.path.exists(mask_path):
                self.strips.append((trace_path, mask_path))

    def __len__(self):
        return len(self.strips)

    def __getitem__(self, idx):
        trace_path, mask_path = self.strips[idx]
        trace = np.array(Image.open(trace_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))

        h, w = trace.shape[:2]
        ps = self.patch_size

        # Random crop
        if h > ps and w > ps:
            y0 = np.random.randint(0, h - ps)
            x0 = np.random.randint(0, w - ps)
            trace = trace[y0:y0 + ps, x0:x0 + ps]
            mask = mask[y0:y0 + ps, x0:x0 + ps]
        else:
            trace = np.pad(
                trace,
                ((0, max(0, ps - h)), (0, max(0, ps - w)), (0, 0)),
                mode="constant", constant_values=255
            )[:ps, :ps]
            mask = np.pad(
                mask,
                ((0, max(0, ps - h)), (0, max(0, ps - w))),
                mode="constant", constant_values=0
            )[:ps, :ps]

        # Weight map (Eq. 4): w(p) = 1 + (α-1)·𝟙[p ∈ M ⊕ B_ρ]
        mask_binary = (mask > 128).astype(np.float32)
        if self.rho > 0:
            import cv2
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * self.rho + 1, 2 * self.rho + 1)
            )
            dilated = cv2.dilate(mask_binary, kernel)
        else:
            dilated = mask_binary
        weight_map = 1.0 + (self.alpha - 1.0) * dilated

        trace_tensor = torch.from_numpy(trace).permute(2, 0, 1).float() / 255.0
        weight_tensor = torch.from_numpy(weight_map).unsqueeze(0).float()
        return trace_tensor, weight_tensor


# ═══════════════════════════════════════════════════════════════════════
#  Serialisation  (quantised latents → bytes)
# ═══════════════════════════════════════════════════════════════════════

def _pack_tensor(t: torch.Tensor) -> bytes:
    """Pack a quantised int16 tensor into zlib-compressed bytes."""
    arr = t.detach().cpu().to(torch.int16).numpy()
    header = struct.pack("<IIII", *arr.shape)          # 16 bytes
    body = zlib.compress(arr.tobytes(), level=9)
    return header + struct.pack("<I", len(body)) + body


def _unpack_tensor(data: bytes, offset: int = 0) -> Tuple[torch.Tensor, int]:
    """Unpack a tensor written by _pack_tensor."""
    b, c, h, w = struct.unpack_from("<IIII", data, offset)
    offset += 16
    body_len = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    body = zlib.decompress(data[offset:offset + body_len])
    arr = np.frombuffer(body, dtype=np.int16).reshape(b, c, h, w)
    return torch.from_numpy(arr.copy()).float(), offset + body_len


# ═══════════════════════════════════════════════════════════════════════
#  Encode / Decode helpers
# ═══════════════════════════════════════════════════════════════════════

def encode_trace_strip(
    model: TraceCoder,
    trace_strip: np.ndarray,
    device: str = "cpu",
) -> Dict:
    """
    Encode a single trace strip image.

    Returns dict with:
        'bitstream'      : bytes
        'decoded_strip'  : np.ndarray (H, W, 3) uint8
        'original_size'  : (H, W)
        'total_bytes'    : int
    """
    model.eval()
    h, w = trace_strip.shape[:2]

    x = torch.from_numpy(trace_strip).permute(2, 0, 1).float() / 255.0
    x = x.unsqueeze(0).to(device)

    # Pad to multiple of 16 (required by 4× down/up sampling)
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    if pad_h > 0 or pad_w > 0:
        x_padded = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=1.0)
    else:
        x_padded = x

    with torch.no_grad():
        comp = model.model.compress(x_padded)
        y_q, z_q = comp["y_q"], comp["z_q"]

        # In-loop decode (for correction layer)
        x_hat = model.model.decompress(y_q, z_q, (h, w))

    decoded_strip = (x_hat.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(
        0, 255
    ).astype(np.uint8)

    # Serialise latents to bytes
    bitstream = _pack_tensor(y_q) + _pack_tensor(z_q)
    # Prepend original size
    bitstream = struct.pack("<HH", h, w) + bitstream

    return {
        "bitstream": bitstream,
        "decoded_strip": decoded_strip,
        "original_size": (h, w),
        "total_bytes": len(bitstream),
    }


def decode_trace_strip(
    model: TraceCoder,
    bitstream: bytes,
    device: str = "cpu",
) -> np.ndarray:
    """
    Decode a trace strip from its bitstream.

    Returns np.ndarray (H, W, 3) uint8.
    """
    model.eval()

    offset = 0
    h, w = struct.unpack_from("<HH", bitstream, offset)
    offset += 4

    y_q, offset = _unpack_tensor(bitstream, offset)
    z_q, offset = _unpack_tensor(bitstream, offset)

    y_q = y_q.to(device)
    z_q = z_q.to(device)

    with torch.no_grad():
        x_hat = model.model.decompress(y_q, z_q, (h, w))

    decoded = (x_hat.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(
        0, 255
    ).astype(np.uint8)
    return decoded


def extract_envelopes_from_strip(
    strip: np.ndarray, threshold: int = 128
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Extract top (a) and bottom (b) envelopes from a decoded trace strip.
    Dark pixels (< threshold in grayscale) are considered trace.
    """
    gray = np.mean(strip, axis=2)
    mask = gray < threshold

    a_env = {}
    b_env = {}
    for x in range(mask.shape[1]):
        col = mask[:, x]
        rows = np.where(col)[0]
        if len(rows) > 0:
            a_env[x] = int(rows[0])
            b_env[x] = int(rows[-1])

    return a_env, b_env


# ═══════════════════════════════════════════════════════════════════════
#  Quick self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Testing TraceCoder (pure PyTorch, no CompressAI)...")

    model = TraceCoder(quality=1)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")

    # Random input
    x = torch.randn(1, 3, 256, 256).clamp(0, 1)
    w = torch.ones(1, 1, 256, 256)

    # Training forward pass
    loss = model.compute_loss(x, w, lmbda=0.01)
    print(f"  Loss:  total={loss['total']:.4f}  rate={loss['rate']:.4f}  "
          f"mse={loss['mse']:.6f}")

    # Compress / decompress round-trip
    strip = (x.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    result = encode_trace_strip(model, strip)
    print(f"  Encoded: {result['total_bytes']:,} bytes")

    decoded = decode_trace_strip(model, result["bitstream"])
    print(f"  Decoded shape: {decoded.shape}")

    diff = np.abs(strip.astype(float) - decoded.astype(float))
    print(f"  Max pixel error: {diff.max():.1f}")
    print(f"  Mean pixel error: {diff.mean():.2f}")
    print("  DONE ✓")
