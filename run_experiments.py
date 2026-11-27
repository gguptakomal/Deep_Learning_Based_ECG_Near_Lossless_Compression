"""
run_experiments.py
==================
One-stop script to run all experiments, sweep τ values, compare
against baselines, and generate a results report.

Usage:
    # Quick demo with synthetic signals (no PTB-XL needed)
    python run_experiments.py --mode demo

    # Sweep τ values on rendered images
    python run_experiments.py --mode tau_sweep --image_dir data/rendered

    # Full comparison: proposed codec vs all baselines
    python run_experiments.py --mode compare --image_dir data/rendered

    # Full pipeline with PTB-XL: download → render → train → evaluate
    python run_experiments.py --mode full --num_images 50 --epochs 30

    # Just download PTB-XL
    python run_experiments.py --mode download
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    PTBXL_DIR, RENDERED_DIR, CHECKPOINT_DIR, OUTPUT_DIR,
    render_cfg, trace_coder_cfg, eval_cfg,
)


def print_header(title: str):
    print(f"\n{'=' * 64}")
    print(f"  {title}")
    print(f"{'=' * 64}\n")


# ═══════════════════════════════════════════════════════════════════════
#  MODE 1: Demo (no PTB-XL needed)
# ═══════════════════════════════════════════════════════════════════════

def run_demo():
    """
    Quick demo using synthetic sine-wave ECG signals.
    No dataset download required.
    Tests: rendering, grid/text coding, correction at τ=0,1,2, baselines.
    """
    print_header("DEMO: Synthetic ECG Compression (no download needed)")

    demo_dir = os.path.join(OUTPUT_DIR, "demo")
    os.makedirs(demo_dir, exist_ok=True)

    # ── 1. Generate 5 synthetic ECG images ──
    print("[1/4] Generating synthetic ECG images...")
    from data.render_ecg import ECGRenderer
    renderer = ECGRenderer()
    record_ids = []

    for i in range(5):
        t = np.linspace(0, 10, 5000)
        signal = np.zeros((5000, 12))
        for lead in range(12):
            freq = 1.0 + 0.1 * lead
            signal[:, lead] = 0.5 * np.sin(2 * np.pi * freq * t)
            signal[:, lead] += 0.1 * np.random.randn(5000)
            # Add QRS-like spikes
            for beat in range(10):
                center = int((beat + 0.5) * 500)
                if center < 5000:
                    spike = np.exp(-0.5 * ((t * 500 - center) / 10) ** 2) * 2
                    signal[:, lead] += spike

        rid = f"demo_synth_{i:03d}"
        renderer.render(signal, 500, output_dir=demo_dir, record_id=rid)
        record_ids.append(rid)
    print(f"  → Created {len(record_ids)} images in {demo_dir}")

    # ── 2. Test grid/text coding overhead ──
    print("\n[2/4] Testing layer coding overhead...")
    from layers.grid_coder import encode_grid
    from layers.text_coder import encode_text

    meta_path = os.path.join(demo_dir, f"{record_ids[0]}_metadata.json")
    with open(meta_path) as f:
        metadata = json.load(f)
    grid_bytes = encode_grid(metadata)
    text_bytes = encode_text(metadata)
    print(f"  Grid parameters : {len(grid_bytes)} bytes")
    print(f"  Text tokens     : {len(text_bytes)} bytes")
    print(f"  Total overhead  : {len(grid_bytes) + len(text_bytes)} bytes")

    # ── 3. Test correction layer at multiple τ ──
    print("\n[3/4] Testing correction layer (τ sweep)...")
    from codec.correction import compute_correction, apply_correction, verify_correction

    envelopes = metadata.get("envelopes", {})
    if envelopes:
        first_lead = list(envelopes.keys())[0]
        env = envelopes[first_lead]
        orig_a = {int(k): v for k, v in env["a"].items()}
        orig_b = {int(k): v for k, v in env["b"].items()}
        dec_a = {x: v + np.random.randint(-3, 4) for x, v in orig_a.items()}
        dec_b = {x: v + np.random.randint(-3, 4) for x, v in orig_b.items()}

        print(f"  {'τ':>4}  {'Flagged':>8}  {'Corr Bytes':>10}  {'Max Err':>8}  {'Bound OK':>8}")
        print(f"  {'─'*4}  {'─'*8}  {'─'*10}  {'─'*8}  {'─'*8}")
        for tau in [0, 1, 2, 3, 5]:
            corr = compute_correction(orig_a, orig_b, dec_a, dec_b, tau=tau)
            ca, cb = apply_correction(dec_a, dec_b, corr, tau=tau)
            v = verify_correction(orig_a, orig_b, ca, cb, tau=tau)
            print(f"  {tau:>4}  {corr['n_flagged']:>8}  {corr['total_bytes']:>10}  "
                  f"{v['max_error']:>8}  {'  ✓' if v['all_within_bound'] else '  ✗':>8}")

    # ── 4. Run baseline codecs ──
    print("\n[4/4] Running baseline comparisons...")
    from evaluation.baselines import run_all_baselines
    import cv2

    for rid in record_ids[:2]:  # just first 2 for speed
        img_path = os.path.join(demo_dir, f"{rid}_composite.png")
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_bytes = os.path.getsize(img_path)

        results = run_all_baselines(image, jpeg_qualities=[50, 85, 95])

        print(f"\n  {rid}:  original = {original_bytes:,} bytes")
        print(f"    {'Codec':>12}  {'Quality':>10}  {'Size':>12}  {'Ratio':>8}")
        print(f"    {'─'*12}  {'─'*10}  {'─'*12}  {'─'*8}")
        for r in results:
            ratio = original_bytes / r['compressed_bytes'] if r['compressed_bytes'] > 0 else 0
            print(f"    {r['codec']:>12}  {str(r['quality']):>10}  "
                  f"{r['compressed_bytes']:>12,}  {ratio:>7.1f}x")

    print_header("DEMO COMPLETE ✓")


# ═══════════════════════════════════════════════════════════════════════
#  MODE 2: τ Sweep
# ═══════════════════════════════════════════════════════════════════════

def run_tau_sweep(image_dir: str, tau_values: List[int] = None,
                  num_images: int = 10, quality: int = 1, device: str = "cpu"):
    """
    Sweep τ values to show the size–error trade-off (RQ2 from the paper).
    """
    if tau_values is None:
        tau_values = [0, 1, 2, 3, 5, 10]

    print_header(f"τ SWEEP: Testing τ = {tau_values}")

    from codec.encoder import ECGEncoder
    from codec.decoder import ECGDecoder
    from evaluation.metrics import pixel_error_metrics
    import cv2

    # Collect record IDs
    all_files = os.listdir(image_dir)
    record_ids = sorted(set(
        f.replace("_composite.png", "")
        for f in all_files if f.endswith("_composite.png")
    ))[:num_images]

    if not record_ids:
        print(f"  No images found in {image_dir}")
        print(f"  Run:  python run_experiments.py --mode demo  first")
        return

    print(f"  Images: {len(record_ids)} from {image_dir}")

    compressed_dir = os.path.join(OUTPUT_DIR, "tau_sweep")
    os.makedirs(compressed_dir, exist_ok=True)

    # Results table
    all_results = []

    for tau in tau_values:
        print(f"\n  ── τ = {tau} ──")
        encoder = ECGEncoder(tau=tau, device=device, quality=quality)
        decoder = ECGDecoder(device=device, quality=quality, verify_hash=True)

        tau_sizes = []
        tau_psnrs = []
        tau_maes = []

        for rid in record_ids:
            try:
                # Encode
                out_path = os.path.join(compressed_dir, f"{rid}_tau{tau}.ecgc")
                stats = encoder.encode_synthetic(image_dir, rid, out_path)

                # Decode
                dec_path = os.path.join(compressed_dir, f"{rid}_tau{tau}.png")
                result = decoder.decode(out_path, dec_path)

                # Measure quality
                original = cv2.imread(
                    os.path.join(image_dir, f"{rid}_composite.png"), cv2.IMREAD_COLOR
                )
                original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                px = pixel_error_metrics(original, result["image"])

                tau_sizes.append(stats["compressed_bytes"])
                tau_psnrs.append(px["psnr"])
                tau_maes.append(px["mae"])

            except Exception as e:
                print(f"    Error on {rid}: {e}")

        if tau_sizes:
            row = {
                "tau": tau,
                "avg_bytes": int(np.mean(tau_sizes)),
                "avg_psnr": float(np.mean(tau_psnrs)),
                "avg_mae": float(np.mean(tau_maes)),
                "n_images": len(tau_sizes),
            }
            all_results.append(row)

    # Print summary table
    print(f"\n{'─' * 64}")
    print(f"  {'τ':>4}  {'Avg Size':>12}  {'Avg PSNR':>10}  {'Avg MAE':>10}  {'N':>4}")
    print(f"  {'─'*4}  {'─'*12}  {'─'*10}  {'─'*10}  {'─'*4}")
    for r in all_results:
        print(f"  {r['tau']:>4}  {r['avg_bytes']:>12,}  {r['avg_psnr']:>10.2f}  "
              f"{r['avg_mae']:>10.4f}  {r['n_images']:>4}")

    # Save
    out_json = os.path.join(OUTPUT_DIR, "tau_sweep_results.json")
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved → {out_json}")

    return all_results


# ═══════════════════════════════════════════════════════════════════════
#  MODE 3: Comparison (proposed vs baselines)
# ═══════════════════════════════════════════════════════════════════════

def run_comparison(image_dir: str, num_images: int = 10,
                   quality: int = 1, device: str = "cpu"):
    """
    Compare proposed codec against all baselines at matched quality/size.
    This answers RQ1 from the paper.
    """
    print_header("COMPARISON: Proposed Codec vs Baselines")

    from codec.encoder import ECGEncoder
    from codec.decoder import ECGDecoder
    from evaluation.baselines import run_all_baselines
    from evaluation.metrics import pixel_error_metrics
    import cv2

    all_files = os.listdir(image_dir)
    record_ids = sorted(set(
        f.replace("_composite.png", "")
        for f in all_files if f.endswith("_composite.png")
    ))[:num_images]

    if not record_ids:
        print(f"  No images in {image_dir}. Run demo first.")
        return

    print(f"  Images: {len(record_ids)}")

    # ── Proposed codec at different τ ──
    proposed_results = {}
    for tau in [0, 1, 2]:
        encoder = ECGEncoder(tau=tau, device=device, quality=quality)
        decoder = ECGDecoder(device=device, quality=quality, verify_hash=True)

        sizes, psnrs = [], []
        comp_dir = os.path.join(OUTPUT_DIR, "comparison")
        os.makedirs(comp_dir, exist_ok=True)

        for rid in record_ids:
            try:
                out_path = os.path.join(comp_dir, f"{rid}_tau{tau}.ecgc")
                stats = encoder.encode_synthetic(image_dir, rid, out_path)

                dec_path = os.path.join(comp_dir, f"{rid}_tau{tau}.png")
                result = decoder.decode(out_path, dec_path)

                original = cv2.imread(
                    os.path.join(image_dir, f"{rid}_composite.png"), cv2.IMREAD_COLOR
                )
                original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                px = pixel_error_metrics(original, result["image"])

                sizes.append(stats["compressed_bytes"])
                psnrs.append(px["psnr"])
            except Exception as e:
                print(f"    Error: {rid} τ={tau}: {e}")

        if sizes:
            proposed_results[f"Ours τ={tau}"] = {
                "avg_bytes": int(np.mean(sizes)),
                "avg_psnr": float(np.mean(psnrs)),
            }

    # ── Baselines ──
    baseline_agg = {}
    for rid in record_ids:
        img_path = os.path.join(image_dir, f"{rid}_composite.png")
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_bytes = os.path.getsize(img_path)

        results = run_all_baselines(image, jpeg_qualities=[50, 85, 95])
        for r in results:
            key = f"{r['codec']} q={r['quality']}"
            if key not in baseline_agg:
                baseline_agg[key] = {"sizes": [], "psnrs": []}
            baseline_agg[key]["sizes"].append(r["compressed_bytes"])

            if "decoded_image" in r:
                px = pixel_error_metrics(image, r["decoded_image"])
                baseline_agg[key]["psnrs"].append(px["psnr"])

    # ── Print comparison table ──
    print(f"\n  {'Method':>25}  {'Avg Size':>12}  {'Avg PSNR':>10}")
    print(f"  {'─'*25}  {'─'*12}  {'─'*10}")

    for name, data in proposed_results.items():
        psnr_str = f"{data['avg_psnr']:.2f}"
        print(f"  {name:>25}  {data['avg_bytes']:>12,}  {psnr_str:>10}")

    print(f"  {'─'*25}  {'─'*12}  {'─'*10}")

    for key in sorted(baseline_agg.keys()):
        bdata = baseline_agg[key]
        avg_size = int(np.mean(bdata["sizes"]))
        if bdata["psnrs"]:
            avg_psnr = f"{np.mean(bdata['psnrs']):.2f}"
        else:
            avg_psnr = "∞ (lossless)"
        print(f"  {key:>25}  {avg_size:>12,}  {avg_psnr:>10}")

    # Save
    all_data = {"proposed": proposed_results, "baselines": {
        k: {"avg_bytes": int(np.mean(v["sizes"])),
            "avg_psnr": float(np.mean(v["psnrs"])) if v["psnrs"] else None}
        for k, v in baseline_agg.items()
    }}
    out_json = os.path.join(OUTPUT_DIR, "comparison_results.json")
    with open(out_json, "w") as f:
        json.dump(all_data, f, indent=2)
    print(f"\n  Results saved → {out_json}")

    # ── Explain what "better" means ──
    print(f"\n{'─' * 64}")
    print("  HOW TO JUDGE RESULTS")
    print(f"{'─' * 64}")
    print("""
  The proposed codec is BETTER than a baseline when:

  1. SMALLER FILE at same quality:
     → Our file size < Baseline file size, while PSNR ≥ baseline PSNR
     → This means: same visual quality, but fewer bytes to transmit

  2. BETTER QUALITY at same file size:
     → Find a baseline with similar file size; if our PSNR is higher,
       the trace is preserved better at the same cost

  3. GUARANTEED TRACE ERROR:
     → No baseline offers a bound on trace pixel error
     → Our τ=0 gives EXACT trace (lossless waveform), τ=1 gives ≤1 px error
     → Even if file size is similar, the guarantee is unique

  4. CLINICAL METRICS PRESERVED (when signal extraction available):
     → R-peak F1 ≈ 1.0 after compression
     → PR/QRS/QT interval differences < noise threshold
     → ST deviation change < clinical significance
""")

    return all_data


# ═══════════════════════════════════════════════════════════════════════
#  MODE 4: Full pipeline with PTB-XL
# ═══════════════════════════════════════════════════════════════════════

def run_download():
    """Download PTB-XL dataset."""
    print_header("DOWNLOAD: PTB-XL Dataset")
    print("  This downloads ~2 GB of 12-lead ECG recordings.")
    print(f"  Target: {PTBXL_DIR}")
    from data.download_ptbxl import download_ptbxl
    download_ptbxl()


def run_full(num_images: int = 50, epochs: int = 30, lmbda: float = 0.01,
             quality: int = 1, device: str = "cpu"):
    """
    Full pipeline: download → render → train → evaluate.
    """
    import torch

    # Step 1: Download PTB-XL
    print_header("STEP 1/4: Download PTB-XL")
    try:
        from data.download_ptbxl import download_ptbxl, load_ptbxl
        download_ptbxl()
        df = load_ptbxl()
        print(f"  Dataset loaded: {len(df)} records")
    except Exception as e:
        print(f"  Download failed: {e}")
        print("  You can download manually from https://physionet.org/content/ptb-xl/")
        print("  Place files in: " + PTBXL_DIR)
        return

    # Step 2: Render synthetic images
    print_header(f"STEP 2/4: Render {num_images} Synthetic ECG Images")
    from data.render_ecg import render_dataset
    render_dataset(num_images=num_images, output_dir=RENDERED_DIR)

    # Step 3: Train trace coder
    print_header(f"STEP 3/4: Train Trace Coder ({epochs} epochs, λ={lmbda})")
    from train import train
    train(
        image_dir=RENDERED_DIR,
        lmbda=lmbda,
        epochs=epochs,
        quality=quality,
        device=device,
    )

    # Step 4: Evaluate
    print_header("STEP 4/4: Evaluate & Compare")
    model_path = os.path.join(
        CHECKPOINT_DIR, f"trace_coder_q{quality}_lam{lmbda}_best.pth"
    )
    if not os.path.exists(model_path):
        model_path = None
        print("  WARNING: No trained model found, using random init")

    run_comparison(RENDERED_DIR, min(20, num_images), quality, device)
    run_tau_sweep(RENDERED_DIR, [0, 1, 2, 3, 5], min(20, num_images), quality, device)


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    import torch

    parser = argparse.ArgumentParser(
        description="ECG Compression Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_experiments.py --mode demo               # Quick test, no download
  python run_experiments.py --mode download            # Download PTB-XL (~2 GB)
  python run_experiments.py --mode tau_sweep           # Sweep τ on demo images
  python run_experiments.py --mode compare             # Compare vs baselines
  python run_experiments.py --mode full --epochs 30    # Full pipeline with PTB-XL
        """
    )
    parser.add_argument("--mode", required=True,
                        choices=["demo", "download", "tau_sweep", "compare", "full"],
                        help="Which experiment to run")
    parser.add_argument("--image_dir", default=os.path.join(OUTPUT_DIR, "demo"),
                        help="Directory with rendered images")
    parser.add_argument("--num_images", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lambda", dest="lmbda", type=float, default=0.01)
    parser.add_argument("--quality", type=int, default=1,
                        help="Model quality 1-8 (higher = more params, slower)")
    parser.add_argument("--tau", type=str, default="0,1,2,3,5",
                        help="Comma-separated τ values to test (e.g. '0,1,2,5')")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print("╔════════════════════════════════════════════════════════════╗")
    print("║  ECG Near-Lossless Compression — Experiment Runner       ║")
    print("╚════════════════════════════════════════════════════════════╝")
    print(f"  Device: {args.device}  |  Mode: {args.mode}")

    start = time.time()

    if args.mode == "demo":
        run_demo()

    elif args.mode == "download":
        run_download()

    elif args.mode == "tau_sweep":
        tau_list = [int(x) for x in args.tau.split(",")]
        run_tau_sweep(args.image_dir, tau_list, args.num_images,
                      args.quality, args.device)

    elif args.mode == "compare":
        run_comparison(args.image_dir, args.num_images,
                       args.quality, args.device)

    elif args.mode == "full":
        run_full(args.num_images, args.epochs, args.lmbda,
                 args.quality, args.device)

    elapsed = time.time() - start
    print(f"\n  Total time: {elapsed:.1f} seconds")


if __name__ == "__main__":
    main()
