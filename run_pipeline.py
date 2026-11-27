"""
run_pipeline.py
===============
End-to-end pipeline script for the ECG near-lossless compression project.

This script orchestrates the full workflow:
  1. Download PTB-XL dataset (if not present)
  2. Render synthetic ECG images with ground-truth layers
  3. Train the trace coder (or load pretrained weights)
  4. Encode test images with the proposed codec
  5. Decode and verify
  6. Run baseline comparisons
  7. Generate evaluation report

Usage:
    python run_pipeline.py --step all         # Run everything
    python run_pipeline.py --step render      # Only render images
    python run_pipeline.py --step train       # Only train
    python run_pipeline.py --step evaluate    # Only evaluate
    python run_pipeline.py --step demo        # Quick demo (5 images)
"""

import os
import sys
import argparse
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    PTBXL_DIR, RENDERED_DIR, CHECKPOINT_DIR, OUTPUT_DIR,
    render_cfg, trace_coder_cfg, eval_cfg,
)


def step_download():
    """Step 1: Download PTB-XL dataset."""
    print("\n" + "=" * 60)
    print("  STEP 1: Download PTB-XL Dataset")
    print("=" * 60)
    from data.download_ptbxl import download_ptbxl
    download_ptbxl()


def step_render(num_images: int = 100):
    """Step 2: Render synthetic ECG images."""
    print("\n" + "=" * 60)
    print(f"  STEP 2: Render {num_images} Synthetic ECG Images")
    print("=" * 60)
    from data.render_ecg import render_dataset
    render_dataset(num_images=num_images, output_dir=RENDERED_DIR)


def step_train(
    epochs: int = 50,
    lmbda: float = 0.01,
    device: str = "cpu",
):
    """Step 3: Train the trace coder."""
    print("\n" + "=" * 60)
    print(f"  STEP 3: Train Trace Coder (λ={lmbda}, {epochs} epochs)")
    print("=" * 60)
    from train import train
    train(
        image_dir=RENDERED_DIR,
        lmbda=lmbda,
        epochs=epochs,
        device=device,
    )


def step_evaluate(
    num_images: int = 20,
    model_path: str = None,
    device: str = "cpu",
):
    """Step 4: Run full evaluation."""
    print("\n" + "=" * 60)
    print(f"  STEP 4: Evaluate on {num_images} images")
    print("=" * 60)
    from evaluation.evaluate import main as eval_main

    # Override sys.argv for the evaluation script
    sys.argv = [
        "evaluate",
        "--image_dir", RENDERED_DIR,
        "--num_images", str(num_images),
        "--device", device,
        "--output_dir", OUTPUT_DIR,
    ]
    if model_path:
        sys.argv.extend(["--model_path", model_path])

    eval_main()


def step_demo(device: str = "cpu"):
    """
    Quick demo: render 5 images, run baselines only (no training needed),
    to verify the pipeline works end to end.
    """
    print("\n" + "=" * 60)
    print("  DEMO: Quick end-to-end test (5 images, baselines only)")
    print("=" * 60)

    demo_dir = os.path.join(OUTPUT_DIR, "demo")
    os.makedirs(demo_dir, exist_ok=True)

    # Check if PTB-XL is available; if not, create synthetic signal
    try:
        from data.download_ptbxl import load_ptbxl, load_signal
        df = load_ptbxl()
        record_ids = []

        from data.render_ecg import ECGRenderer
        renderer = ECGRenderer()

        for ecg_id, row in df.head(5).iterrows():
            signal = load_signal(row["signal_file"])
            rid = f"demo_{ecg_id:05d}"
            renderer.render(
                signal, 500, output_dir=demo_dir, record_id=rid,
            )
            record_ids.append(rid)
            print(f"  Rendered {rid}")

    except Exception as e:
        print(f"  PTB-XL not available ({e}), using synthetic signals...")
        import numpy as np
        from data.render_ecg import ECGRenderer

        renderer = ECGRenderer()
        record_ids = []

        for i in range(5):
            # Generate a simple synthetic ECG-like signal
            t = np.linspace(0, 10, 5000)
            signal = np.zeros((5000, 12))
            for lead in range(12):
                # Simple sine wave + noise as placeholder
                freq = 1.0 + 0.1 * lead
                signal[:, lead] = (
                    0.5 * np.sin(2 * np.pi * freq * t)
                    + 0.1 * np.random.randn(5000)
                )
                # Add QRS-like spike
                for beat in range(10):
                    center = int((beat + 0.5) * 500)
                    if center < 5000:
                        spike = np.exp(-0.5 * ((t * 500 - center) / 10) ** 2) * 2
                        signal[:, lead] += spike

            rid = f"demo_synth_{i:03d}"
            renderer.render(
                signal, 500, output_dir=demo_dir, record_id=rid,
            )
            record_ids.append(rid)
            print(f"  Rendered {rid}")

    # Run baselines
    print("\nRunning baseline codecs...")
    from evaluation.baselines import run_all_baselines
    import cv2

    for rid in record_ids:
        img_path = os.path.join(demo_dir, f"{rid}_composite.png")
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_bytes = os.path.getsize(img_path)

        results = run_all_baselines(image, jpeg_qualities=[50, 85])

        print(f"\n  {rid}:")
        print(f"    Original PNG: {original_bytes:,} bytes")
        for r in results:
            ratio = original_bytes / r["compressed_bytes"] if r["compressed_bytes"] > 0 else 0
            print(f"    {r['codec']:>10} q={str(r['quality']):>8}: "
                  f"{r['compressed_bytes']:>10,} bytes ({ratio:.2f}x)")

    # Test grid and text coder
    print("\nTesting grid/text coders...")
    from layers.grid_coder import encode_grid, decode_grid, render_grid_from_params
    from layers.text_coder import encode_text, decode_text

    meta_path = os.path.join(demo_dir, f"{record_ids[0]}_metadata.json")
    with open(meta_path) as f:
        metadata = json.load(f)

    grid_bytes = encode_grid(metadata)
    text_bytes = encode_text(metadata)
    print(f"  Grid encoded: {len(grid_bytes)} bytes")
    print(f"  Text encoded: {len(text_bytes)} bytes")
    print(f"  Total metadata overhead: {len(grid_bytes) + len(text_bytes)} bytes")

    # Test correction layer
    print("\nTesting correction layer...")
    from codec.correction import compute_correction, apply_correction, verify_correction

    # Use first lead's envelope from metadata
    envelopes = metadata.get("envelopes", {})
    if envelopes:
        first_lead = list(envelopes.keys())[0]
        env = envelopes[first_lead]
        orig_a = {int(k): v for k, v in env["a"].items()}
        orig_b = {int(k): v for k, v in env["b"].items()}

        # Simulate decoded envelopes with small errors
        import numpy as np
        dec_a = {x: v + np.random.randint(-2, 3) for x, v in orig_a.items()}
        dec_b = {x: v + np.random.randint(-2, 3) for x, v in orig_b.items()}

        for tau in [0, 1, 2]:
            corr = compute_correction(orig_a, orig_b, dec_a, dec_b, tau=tau)
            ca, cb = apply_correction(dec_a, dec_b, corr, tau=tau)
            verify = verify_correction(orig_a, orig_b, ca, cb, tau=tau)
            print(f"  τ={tau}: flagged={corr['n_flagged']}, "
                  f"correction_bytes={corr['total_bytes']}, "
                  f"max_error={verify['max_error']}, "
                  f"bound_ok={verify['all_within_bound']}")

    print("\n" + "=" * 60)
    print("  DEMO COMPLETE ✓")
    print("=" * 60)


def main():
    import torch

    parser = argparse.ArgumentParser(
        description="ECG Near-Lossless Compression Pipeline"
    )
    parser.add_argument(
        "--step",
        choices=["all", "download", "render", "train", "evaluate", "demo"],
        default="demo",
        help="Which pipeline step to run",
    )
    parser.add_argument("--num_images", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lambda", dest="lmbda", type=float, default=0.01)
    parser.add_argument("--model_path", default=None)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    print("╔════════════════════════════════════════════════════════════╗")
    print("║  Deep Learning based ECG Near-Lossless Compression       ║")
    print("║  Trace-First Layered Architecture                        ║")
    print("╚════════════════════════════════════════════════════════════╝")
    print(f"Device: {args.device}")

    start = time.time()

    if args.step == "demo":
        step_demo(args.device)

    elif args.step == "download":
        step_download()

    elif args.step == "render":
        step_render(args.num_images)

    elif args.step == "train":
        step_train(args.epochs, args.lmbda, args.device)

    elif args.step == "evaluate":
        step_evaluate(args.num_images, args.model_path, args.device)

    elif args.step == "all":
        step_download()
        step_render(args.num_images)
        step_train(args.epochs, args.lmbda, args.device)
        step_evaluate(
            min(20, args.num_images), args.model_path, args.device,
        )

    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed:.1f} seconds")


if __name__ == "__main__":
    main()
