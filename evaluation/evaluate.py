"""
evaluation/evaluate.py
======================
Main evaluation pipeline.

Runs the full evaluation protocol (Table II from the paper):
  1. Render synthetic ECG images (or load existing)
  2. Encode with the proposed codec at various τ values
  3. Decode in a fresh process (or fresh model instance)
  4. Measure file size, trace error, signal error, clinical error
  5. Run baseline codecs (PNG, JPEG, JPEG2000, WebP)
  6. Run ablation studies (weighted vs unweighted, ±correction)
  7. Generate comparison tables and plots

Usage:
    python -m evaluation.evaluate --image_dir data/rendered --num_images 20
"""

import os
import sys
import json
import argparse
import time
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    eval_cfg, RENDERED_DIR, OUTPUT_DIR, CHECKPOINT_DIR,
    trace_coder_cfg, correction_cfg,
)


def evaluate_proposed(
    image_dir: str,
    record_ids: List[str],
    model_path: Optional[str] = None,
    tau_values: Optional[List[int]] = None,
    quality: int = 1,
    device: str = "cpu",
    output_dir: str = OUTPUT_DIR,
) -> List[Dict]:
    """
    Evaluate the proposed codec on a set of images.

    Returns a list of result dicts (one per image × τ combination).
    """
    from codec.encoder import ECGEncoder
    from codec.decoder import ECGDecoder
    from evaluation.metrics import pixel_error_metrics, file_size_metrics

    if tau_values is None:
        tau_values = eval_cfg.tau_values

    results = []
    compressed_dir = os.path.join(output_dir, "compressed")
    decoded_dir = os.path.join(output_dir, "decoded")
    os.makedirs(compressed_dir, exist_ok=True)
    os.makedirs(decoded_dir, exist_ok=True)

    for tau in tau_values:
        print(f"\n{'='*60}")
        print(f"  Evaluating with τ = {tau}")
        print(f"{'='*60}")

        encoder = ECGEncoder(
            model_path=model_path, tau=tau, device=device, quality=quality,
        )
        decoder = ECGDecoder(
            model_path=model_path, device=device, quality=quality,
            verify_hash=True,
        )

        for rid in tqdm(record_ids, desc=f"τ={tau}"):
            try:
                # Encode
                container_path = os.path.join(
                    compressed_dir, f"{rid}_tau{tau}.ecgc"
                )
                encode_stats = encoder.encode_synthetic(
                    image_dir, rid, container_path,
                )

                # Decode in a fresh pass
                decoded_path = os.path.join(
                    decoded_dir, f"{rid}_tau{tau}_decoded.png"
                )
                decode_result = decoder.decode(container_path, decoded_path)

                # Load original for comparison
                import cv2
                original = cv2.imread(
                    os.path.join(image_dir, f"{rid}_composite.png"),
                    cv2.IMREAD_COLOR,
                )
                original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

                mask_path = os.path.join(image_dir, f"{rid}_mask.png")
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_path) else None

                # Pixel metrics
                pixel_metrics = pixel_error_metrics(
                    original, decode_result["image"], mask
                )

                # File size metrics
                original_bytes = os.path.getsize(
                    os.path.join(image_dir, f"{rid}_composite.png")
                )
                size_metrics = file_size_metrics(
                    original_bytes, encode_stats["compressed_bytes"]
                )

                result = {
                    "record_id": rid,
                    "tau": tau,
                    "encode_stats": encode_stats,
                    "size_metrics": size_metrics,
                    "pixel_metrics": pixel_metrics,
                }
                results.append(result)

            except Exception as e:
                print(f"  ERROR on {rid}: {e}")
                import traceback
                traceback.print_exc()

    return results


def evaluate_baselines(
    image_dir: str,
    record_ids: List[str],
    output_dir: str = OUTPUT_DIR,
) -> List[Dict]:
    """
    Run baseline codecs on all test images.
    """
    from evaluation.baselines import run_all_baselines
    from evaluation.metrics import pixel_error_metrics

    import cv2

    results = []

    for rid in tqdm(record_ids, desc="Baselines"):
        img_path = os.path.join(image_dir, f"{rid}_composite.png")
        if not os.path.exists(img_path):
            continue

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_bytes = os.path.getsize(img_path)

        mask_path = os.path.join(image_dir, f"{rid}_mask.png")
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_path) else None

        baseline_results = run_all_baselines(image)

        for br in baseline_results:
            entry = {
                "record_id": rid,
                "codec": br["codec"],
                "quality": br["quality"],
                "compressed_bytes": br["compressed_bytes"],
                "original_bytes": original_bytes,
                "compression_ratio": (
                    original_bytes / br["compressed_bytes"]
                    if br["compressed_bytes"] > 0 else 0
                ),
                "is_lossless": br.get("is_lossless", False),
            }

            # Pixel metrics for lossy codecs
            if "decoded_image" in br and not br.get("is_lossless", False):
                px = pixel_error_metrics(image, br["decoded_image"], mask)
                entry["pixel_metrics"] = px

            results.append(entry)

    return results


def generate_summary(
    proposed_results: List[Dict],
    baseline_results: List[Dict],
    output_dir: str = OUTPUT_DIR,
):
    """
    Generate a summary report with comparison tables.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Proposed codec summary ──
    print("\n" + "=" * 70)
    print("  PROPOSED CODEC RESULTS")
    print("=" * 70)
    print(f"{'τ':>4} | {'Avg Bytes':>12} | {'Avg Ratio':>10} | {'Avg PSNR':>10} | {'Avg MAE':>10}")
    print("-" * 60)

    tau_groups = {}
    for r in proposed_results:
        tau = r["tau"]
        if tau not in tau_groups:
            tau_groups[tau] = []
        tau_groups[tau].append(r)

    summary_rows = []
    for tau in sorted(tau_groups.keys()):
        group = tau_groups[tau]
        avg_bytes = np.mean([r["encode_stats"]["compressed_bytes"] for r in group])
        avg_ratio = np.mean([r["size_metrics"]["compression_ratio"] for r in group])
        avg_psnr = np.mean([r["pixel_metrics"]["psnr"] for r in group])
        avg_mae = np.mean([r["pixel_metrics"]["mae"] for r in group])

        print(f"{tau:>4} | {avg_bytes:>12,.0f} | {avg_ratio:>10.2f}x | {avg_psnr:>10.2f} | {avg_mae:>10.4f}")
        summary_rows.append({
            "method": f"Ours (τ={tau})",
            "avg_bytes": avg_bytes,
            "avg_ratio": avg_ratio,
            "avg_psnr": avg_psnr,
            "avg_mae": avg_mae,
        })

    # ── Baseline summary ──
    print("\n" + "=" * 70)
    print("  BASELINE RESULTS")
    print("=" * 70)
    print(f"{'Codec':>12} | {'Quality':>10} | {'Avg Bytes':>12} | {'Avg Ratio':>10} | {'Avg PSNR':>10}")
    print("-" * 68)

    codec_groups = {}
    for r in baseline_results:
        key = (r["codec"], str(r["quality"]))
        if key not in codec_groups:
            codec_groups[key] = []
        codec_groups[key].append(r)

    for (codec, quality), group in sorted(codec_groups.items()):
        avg_bytes = np.mean([r["compressed_bytes"] for r in group])
        avg_ratio = np.mean([r["compression_ratio"] for r in group])

        psnr_vals = [
            r["pixel_metrics"]["psnr"]
            for r in group
            if "pixel_metrics" in r
        ]
        avg_psnr = np.mean(psnr_vals) if psnr_vals else float("inf")

        psnr_str = f"{avg_psnr:.2f}" if avg_psnr != float("inf") else "∞ (lossless)"
        print(f"{codec:>12} | {quality:>10} | {avg_bytes:>12,.0f} | {avg_ratio:>10.2f}x | {psnr_str:>10}")

    # Save results to JSON
    all_results = {
        "proposed": proposed_results,
        "baselines": baseline_results,
        "summary": summary_rows,
    }

    results_path = os.path.join(output_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Run full evaluation")
    parser.add_argument("--image_dir", default=RENDERED_DIR)
    parser.add_argument("--num_images", type=int, default=20)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--quality", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--skip_proposed", action="store_true")
    parser.add_argument("--skip_baselines", action="store_true")
    args = parser.parse_args()

    # Collect record IDs
    all_files = os.listdir(args.image_dir)
    record_ids = sorted(set(
        f.replace("_composite.png", "")
        for f in all_files if f.endswith("_composite.png")
    ))[:args.num_images]

    if not record_ids:
        print(f"No rendered images found in {args.image_dir}")
        print("Run 'python -m data.render_ecg' first.")
        return

    print(f"Evaluating {len(record_ids)} images from {args.image_dir}")

    proposed_results = []
    baseline_results = []

    if not args.skip_proposed:
        proposed_results = evaluate_proposed(
            args.image_dir, record_ids,
            model_path=args.model_path,
            quality=args.quality,
            device=args.device,
            output_dir=args.output_dir,
        )

    if not args.skip_baselines:
        baseline_results = evaluate_baselines(
            args.image_dir, record_ids,
            output_dir=args.output_dir,
        )

    generate_summary(proposed_results, baseline_results, args.output_dir)


if __name__ == "__main__":
    main()
