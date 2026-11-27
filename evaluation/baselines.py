"""
evaluation/baselines.py
=======================
Baseline codec implementations for comparison.

Baselines (from the paper, Section VI):
  - PNG   (lossless)
  - JPEG  (lossy, sweep quality)
  - JPEG 2000 (lossy/lossless)
  - WebP  (lossy, sweep quality)
  - JPEG XL (lossy/lossless) — via Pillow if available, else skipped

Each baseline encodes the full composite image (grid + text + trace)
and reports total file size. This is the fair comparison: the proposed
method's total container size vs each baseline's compressed size.
"""

import os
import io
import tempfile
import numpy as np
from PIL import Image
from typing import Dict, List, Optional


def compress_png(image: np.ndarray) -> Dict:
    """Compress with PNG (lossless)."""
    img = Image.fromarray(image)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    compressed_bytes = buf.tell()
    return {
        "codec": "PNG",
        "quality": "lossless",
        "compressed_bytes": compressed_bytes,
        "is_lossless": True,
    }


def compress_jpeg(image: np.ndarray, quality: int = 85) -> Dict:
    """Compress with JPEG at given quality (1-100)."""
    img = Image.fromarray(image)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    compressed_bytes = buf.tell()

    # Decode to measure distortion
    buf.seek(0)
    decoded = np.array(Image.open(buf).convert("RGB"))

    return {
        "codec": "JPEG",
        "quality": quality,
        "compressed_bytes": compressed_bytes,
        "decoded_image": decoded,
        "is_lossless": False,
    }


def compress_jpeg2000(image: np.ndarray, quality_mode: str = "rates",
                      quality_val: float = 0) -> Dict:
    """
    Compress with JPEG 2000.

    quality_mode='rates', quality_val=0 → lossless
    quality_mode='rates', quality_val=X → target X bits/pixel
    """
    img = Image.fromarray(image)
    buf = io.BytesIO()

    try:
        if quality_val == 0:
            img.save(buf, format="JPEG2000", irreversible=False)
        else:
            # Pillow doesn't support rate control directly for JPEG2000
            # Use quality_layers parameter
            img.save(
                buf, format="JPEG2000",
                irreversible=True,
                quality_mode=quality_mode,
                quality_layers=[quality_val],
            )
    except Exception as e:
        return {
            "codec": "JPEG2000",
            "quality": quality_val,
            "compressed_bytes": 0,
            "error": str(e),
            "is_lossless": quality_val == 0,
        }

    compressed_bytes = buf.tell()

    buf.seek(0)
    decoded = np.array(Image.open(buf).convert("RGB"))

    return {
        "codec": "JPEG2000",
        "quality": quality_val,
        "compressed_bytes": compressed_bytes,
        "decoded_image": decoded,
        "is_lossless": quality_val == 0,
    }


def compress_webp(image: np.ndarray, quality: int = 85,
                  lossless: bool = False) -> Dict:
    """Compress with WebP."""
    img = Image.fromarray(image)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality, lossless=lossless)
    compressed_bytes = buf.tell()

    buf.seek(0)
    decoded = np.array(Image.open(buf).convert("RGB"))

    return {
        "codec": "WebP",
        "quality": "lossless" if lossless else quality,
        "compressed_bytes": compressed_bytes,
        "decoded_image": decoded,
        "is_lossless": lossless,
    }


def run_all_baselines(
    image: np.ndarray,
    jpeg_qualities: Optional[List[int]] = None,
    webp_qualities: Optional[List[int]] = None,
) -> List[Dict]:
    """
    Run all baseline codecs on a single image.

    Parameters
    ----------
    image : np.ndarray (H, W, 3) uint8
    jpeg_qualities : list of int — JPEG quality levels to sweep
    webp_qualities : list of int — WebP quality levels to sweep

    Returns
    -------
    results : list of dicts, one per codec/quality combination
    """
    if jpeg_qualities is None:
        jpeg_qualities = [10, 20, 30, 50, 70, 85, 95]
    if webp_qualities is None:
        webp_qualities = [10, 30, 50, 70, 85, 95]

    results = []

    # PNG (lossless)
    results.append(compress_png(image))

    # JPEG (lossy sweep)
    for q in jpeg_qualities:
        results.append(compress_jpeg(image, quality=q))

    # JPEG 2000 (lossless + lossy)
    results.append(compress_jpeg2000(image, quality_val=0))  # lossless
    for rate in [0.5, 1.0, 2.0]:
        results.append(compress_jpeg2000(image, quality_val=rate))

    # WebP (lossless + lossy sweep)
    results.append(compress_webp(image, lossless=True))
    for q in webp_qualities:
        results.append(compress_webp(image, quality=q))

    return results


def format_results_table(results: List[Dict], original_bytes: int) -> str:
    """Format baseline results as a markdown table."""
    lines = ["| Codec | Quality | Bytes | Ratio | BPP |",
             "|-------|---------|-------|-------|-----|"]

    h_w_pixels = None  # will compute from first result if available

    for r in results:
        if "error" in r:
            continue
        codec = r["codec"]
        quality = r["quality"]
        comp_bytes = r["compressed_bytes"]
        ratio = original_bytes / comp_bytes if comp_bytes > 0 else 0
        lines.append(
            f"| {codec} | {quality} | {comp_bytes:,} | {ratio:.2f}x | — |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    # Test with a synthetic image
    print("Testing baseline codecs...")
    test_img = np.random.randint(200, 256, (1700, 2200, 3), dtype=np.uint8)
    # Make it look more like an ECG (mostly white/pink with dark lines)
    test_img[:, :, :] = 255
    for x in range(0, 2200, 40):
        test_img[:, x:x + 1, :] = (255, 200, 200)
    for y in range(0, 1700, 40):
        test_img[y:y + 1, :, :] = (255, 200, 200)

    results = run_all_baselines(test_img)
    original_size = test_img.nbytes
    print(f"\nOriginal size (uncompressed): {original_size:,} bytes")
    print(format_results_table(results, original_size))
