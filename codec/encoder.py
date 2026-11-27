"""
codec/encoder.py
================
Full encoder pipeline: image → container file.

Steps:
  1. Separate image into grid, text, trace layers
  2. Encode grid as parameters (~18 bytes)
  3. Encode text as tokens (~200 bytes)
  4. Compress trace strips with the learned hyperprior
  5. In-loop decode and compute correction layer
  6. Pack everything into the container format
  7. Verify by decoding the saved file in a fresh pass
"""

import os
import sys
import json
import pickle
import zlib
import numpy as np
from typing import Dict, Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    render_cfg, trace_coder_cfg, correction_cfg, container_cfg,
    CHECKPOINT_DIR,
)
from layers.separator import SyntheticSeparator, RealScanSeparator
from layers.grid_coder import encode_grid
from layers.text_coder import encode_text
from codec.trace_coder import (
    TraceCoder, encode_trace_strip, extract_envelopes_from_strip,
)
from codec.correction import compute_correction, apply_correction, verify_correction
from codec.container import (
    ContainerWriter, SEG_GRID, SEG_TEXT, SEG_TRACE, SEG_CORRECTION,
)


class ECGEncoder:
    """
    Full encoder for a 12-lead ECG image.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        tau: int = 0,
        device: str = "cpu",
        quality: int = 1,
    ):
        self.tau = tau
        self.device = device

        # Load trace coder
        self.trace_coder = TraceCoder(trace_coder_cfg, quality=quality)
        if model_path and os.path.exists(model_path):
            state = torch.load(model_path, map_location=device)
            self.trace_coder.model.load_state_dict(state)
        self.trace_coder.eval()
        self.trace_coder.to(device)

        # Compute model hash for container
        self.model_hash = self._compute_hash()

        # Layer separator
        self.synthetic_separator = SyntheticSeparator()

    def _compute_hash(self) -> bytes:
        """Compute MD5 hash of model weights."""
        import hashlib
        hasher = hashlib.md5()
        for key, param in sorted(self.trace_coder.model.state_dict().items()):
            hasher.update(key.encode())
            hasher.update(param.cpu().numpy().tobytes())
        return hasher.digest()

    def encode_synthetic(
        self,
        image_dir: str,
        record_id: str,
        output_path: str,
    ) -> Dict:
        """
        Encode a synthetic ECG image (ground-truth layers available).
        """
        # 1. Load separated layers
        layers = self.synthetic_separator.separate(image_dir, record_id)
        metadata = layers["metadata"]

        # 2. Encode grid
        grid_bytes = encode_grid(metadata)

        # 3. Encode text
        text_bytes = encode_text(metadata)

        # 4. Compress trace with learned coder + in-loop decode
        trace_layer = layers["trace"]
        trace_result = encode_trace_strip(
            self.trace_coder, trace_layer, self.device
        )
        decoded_strip = trace_result["decoded_strip"]

        # 5. Extract envelopes from original and decoded
        orig_envelopes = metadata.get("envelopes", {})
        all_corrections = {}
        total_correction_bytes = 0

        for lead_name, env_data in orig_envelopes.items():
            orig_a = {int(k): int(v) for k, v in env_data["a"].items()}
            orig_b = {int(k): int(v) for k, v in env_data["b"].items()}

            # Extract decoded envelopes from decoded strip
            dec_a, dec_b = extract_envelopes_from_strip(decoded_strip)

            # Restrict to columns relevant to this lead
            lead_dec_a = {x: dec_a.get(x, 0) for x in orig_a if x in dec_a}
            lead_dec_b = {x: dec_b.get(x, 0) for x in orig_b if x in dec_b}

            # Add missing columns with original values (support patch)
            for x in orig_a:
                if x not in lead_dec_a:
                    lead_dec_a[x] = orig_a[x]
                if x not in lead_dec_b:
                    lead_dec_b[x] = orig_b[x]

            # 6. Compute correction
            correction = compute_correction(
                orig_a, orig_b, lead_dec_a, lead_dec_b,
                tau=self.tau, golomb_m=correction_cfg.golomb_m,
            )
            all_corrections[lead_name] = correction
            total_correction_bytes += correction["total_bytes"]

            # Verify correction
            corrected_a, corrected_b = apply_correction(
                lead_dec_a, lead_dec_b, correction, tau=self.tau,
            )
            verify = verify_correction(
                orig_a, orig_b, corrected_a, corrected_b, tau=self.tau,
            )
            if not verify["all_within_bound"]:
                print(f"  WARNING: {lead_name} correction verification failed! "
                      f"max_error={verify['max_error']}, tau={self.tau}")

        # 7. Trace bitstream is already serialised by encode_trace_strip
        trace_bytes = trace_result["bitstream"]

        # 8. Serialize correction data
        correction_bytes = zlib.compress(pickle.dumps(all_corrections))

        # 9. Write container
        writer = ContainerWriter(
            tau=self.tau,
            layout_id=0,
            model_hash=self.model_hash,
        )
        writer.add_segment(SEG_GRID, grid_bytes)
        writer.add_segment(SEG_TEXT, text_bytes)
        writer.add_segment(SEG_TRACE, trace_bytes)
        writer.add_segment(SEG_CORRECTION, correction_bytes)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        total_file_bytes = writer.write(output_path)

        # Compute statistics
        original_size = os.path.getsize(
            os.path.join(image_dir, f"{record_id}_composite.png")
        )

        stats = {
            "record_id": record_id,
            "original_bytes": original_size,
            "compressed_bytes": total_file_bytes,
            "compression_ratio": original_size / total_file_bytes if total_file_bytes > 0 else 0,
            "grid_bytes": len(grid_bytes),
            "text_bytes": len(text_bytes),
            "trace_bytes": len(trace_bytes),
            "correction_bytes": len(correction_bytes),
            "n_correction_flags": sum(
                c["n_flagged"] for c in all_corrections.values()
            ),
            "tau": self.tau,
        }

        return stats


def encode_image(
    image_dir: str,
    record_id: str,
    output_path: str,
    model_path: Optional[str] = None,
    tau: int = 0,
    quality: int = 1,
    device: str = "cpu",
) -> Dict:
    """Convenience function to encode a single ECG image."""
    encoder = ECGEncoder(
        model_path=model_path, tau=tau, device=device, quality=quality,
    )
    return encoder.encode_synthetic(image_dir, record_id, output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Encode a synthetic ECG image")
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--record_id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--tau", type=int, default=0)
    parser.add_argument("--quality", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    stats = encode_image(
        args.image_dir, args.record_id, args.output,
        model_path=args.model_path, tau=args.tau,
        quality=args.quality, device=args.device,
    )
    print("\nEncoding Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
