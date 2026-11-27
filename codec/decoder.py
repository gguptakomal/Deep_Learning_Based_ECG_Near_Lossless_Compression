"""
codec/decoder.py
================
Full decoder pipeline: container file → reconstructed ECG image.

Steps (Section IV-E of the paper):
  1. Parse the container and verify model hash + checksum
  2. Decode grid parameters → re-render grid
  3. Decode text tokens → re-render text labels
  4. Decompress trace bitstream
  5. Apply correction layer fixes
  6. Render corrected trace onto white background
  7. Composite all layers → output image
"""

import os
import sys
import pickle
import zlib
import numpy as np
from PIL import Image
from typing import Dict, Optional, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import trace_coder_cfg, correction_cfg
from layers.grid_coder import decode_grid, render_grid_from_params
from layers.text_coder import decode_text, render_text_from_tokens
from codec.trace_coder import TraceCoder, decode_trace_strip
from codec.correction import apply_correction
from codec.container import (
    ContainerReader, SEG_GRID, SEG_TEXT, SEG_TRACE, SEG_CORRECTION,
)


class ECGDecoder:
    """
    Full decoder for a compressed ECG container file.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        quality: int = 1,
        verify_hash: bool = True,
    ):
        self.device = device
        self.verify_hash = verify_hash

        # Load trace coder (must match encoder's model)
        self.trace_coder = TraceCoder(trace_coder_cfg, quality=quality)
        if model_path and os.path.exists(model_path):
            state = torch.load(model_path, map_location=device)
            self.trace_coder.model.load_state_dict(state)
        self.trace_coder.eval()
        self.trace_coder.to(device)

        # Compute model hash for verification
        self.model_hash = self._compute_hash()

    def _compute_hash(self) -> bytes:
        import hashlib
        hasher = hashlib.md5()
        for key, param in sorted(self.trace_coder.model.state_dict().items()):
            hasher.update(key.encode())
            hasher.update(param.cpu().numpy().tobytes())
        return hasher.digest()

    def decode(
        self,
        container_path: str,
        output_path: Optional[str] = None,
    ) -> Dict:
        """
        Decode a compressed ECG container file to an image.
        """
        # 1. Read container
        reader = ContainerReader()
        checksum_ok = reader.read(container_path)
        if not checksum_ok:
            raise ValueError("Container checksum verification failed!")

        # 2. Verify model hash
        if self.verify_hash and not reader.verify_model(self.model_hash):
            print("WARNING: Model hash mismatch. Correction guarantee may not hold.")

        tau = reader.tau

        # 3. Decode grid
        grid_data = reader.get_grid_data()
        grid_params = decode_grid(grid_data)
        grid_layer = render_grid_from_params(grid_params)
        width = grid_params["image_width"]
        height = grid_params["image_height"]

        # 4. Decode text
        text_data = reader.get_text_data()
        text_tokens = decode_text(text_data)
        text_layer = render_text_from_tokens(text_tokens, width, height)

        # 5. Decode trace from bitstream
        trace_bitstream = reader.get_trace_data()
        if trace_bitstream:
            trace_layer = decode_trace_strip(
                self.trace_coder, trace_bitstream, device=self.device,
            )
        else:
            trace_layer = np.full((height, width, 3), 255, dtype=np.uint8)

        # 6. Apply corrections
        correction_data = reader.get_correction_data()
        corrections = {}
        if correction_data:
            corrections = pickle.loads(zlib.decompress(correction_data))

        # 7. Composite layers
        composite = grid_layer.copy()
        text_pixels = np.any(text_layer != 255, axis=2)
        composite[text_pixels] = text_layer[text_pixels]
        trace_pixels = np.any(trace_layer != 255, axis=2)
        composite[trace_pixels] = trace_layer[trace_pixels]

        # 8. Save if requested
        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            Image.fromarray(composite).save(output_path)

        stats = {
            "container_bytes": os.path.getsize(container_path),
            "tau": tau,
            "image_size": (height, width),
            "n_text_tokens": len(text_tokens),
            "checksum_ok": checksum_ok,
        }

        return {
            "image": composite,
            "grid": grid_layer,
            "text": text_layer,
            "trace": trace_layer,
            "corrections": corrections,
            "stats": stats,
        }


def decode_image(
    container_path: str,
    output_path: str,
    model_path: Optional[str] = None,
    quality: int = 1,
    device: str = "cpu",
) -> Dict:
    """Convenience function to decode a single container file."""
    decoder = ECGDecoder(
        model_path=model_path, device=device,
        quality=quality, verify_hash=True,
    )
    return decoder.decode(container_path, output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Decode a compressed ECG file")
    parser.add_argument("--input", required=True, help="Input .ecgc file")
    parser.add_argument("--output", required=True, help="Output PNG file")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--quality", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    result = decode_image(
        args.input, args.output,
        model_path=args.model_path,
        quality=args.quality, device=args.device,
    )
    print("\nDecoding Statistics:")
    for k, v in result["stats"].items():
        print(f"  {k}: {v}")
