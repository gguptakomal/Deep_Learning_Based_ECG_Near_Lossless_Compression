"""
train.py
========
Training script for the trace coder (CompressAI hyperprior with
trace-weighted loss).

Usage:
    python train.py --image_dir data/rendered --epochs 100 --lambda 0.01

The model is trained to minimise a trace-weighted rate-distortion loss
(Eq. 3-4 from the paper): pixels on/near the waveform trace receive
higher weight (α) than background pixels, so the learned codec
concentrates its bit budget on the clinically important trace.
"""

import os
import sys
import argparse
import json
import time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    trace_coder_cfg, CHECKPOINT_DIR, RENDERED_DIR, eval_cfg,
)
from codec.trace_coder import TraceCoder, TraceStripDataset


def train(
    image_dir: str,
    lmbda: float = 0.01,
    alpha: float = 10.0,
    rho: int = 3,
    quality: int = 1,
    epochs: int = 100,
    batch_size: int = 8,
    patch_size: int = 256,
    lr: float = 1e-4,
    device: str = "cpu",
    checkpoint_dir: str = CHECKPOINT_DIR,
    val_every: int = 5,
):
    """
    Train the trace coder.

    Parameters
    ----------
    image_dir : str
        Directory with rendered trace strips and masks.
    lmbda : float
        Rate-distortion trade-off parameter.
    alpha : float
        Weight multiplier for trace pixels.
    rho : int
        Dilation radius around trace mask.
    quality : int
        CompressAI quality level (1-8) for initialisation.
    epochs : int
        Number of training epochs.
    batch_size : int
    patch_size : int
        Random crop size for training.
    lr : float
        Learning rate.
    device : str
        'cpu' or 'cuda'.
    checkpoint_dir : str
        Where to save model checkpoints.
    val_every : int
        Evaluate on validation set every N epochs.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ── Collect record IDs ──
    all_files = os.listdir(image_dir)
    record_ids = sorted(set(
        f.replace("_trace.png", "")
        for f in all_files if f.endswith("_trace.png")
    ))

    if not record_ids:
        print(f"No trace strips found in {image_dir}.")
        print("Run 'python -m data.render_ecg' first.")
        return

    # Split into train/val (80/20 simple split for the prototype)
    n_val = max(1, len(record_ids) // 5)
    val_ids = record_ids[-n_val:]
    train_ids = record_ids[:-n_val]

    print(f"Training records: {len(train_ids)}")
    print(f"Validation records: {len(val_ids)}")

    # ── Datasets ──
    train_dataset = TraceStripDataset(
        image_dir, train_ids,
        patch_size=patch_size, alpha=alpha, rho=rho, augment=True,
    )
    val_dataset = TraceStripDataset(
        image_dir, val_ids,
        patch_size=patch_size, alpha=alpha, rho=rho, augment=False,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=(device != "cpu"),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0,
    )

    # ── Model ──
    model = TraceCoder(trace_coder_cfg, quality=quality)
    model = model.to(device)
    model.train()

    # ── Optimizer ──
    optimizer = optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10,
    )

    # ── Training log ──
    log = {
        "config": {
            "lambda": lmbda, "alpha": alpha, "rho": rho,
            "quality": quality, "lr": lr, "batch_size": batch_size,
            "patch_size": patch_size,
        },
        "history": [],
    }

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for x, w in pbar:
            x = x.to(device)
            w = w.to(device)

            optimizer.zero_grad()
            losses = model.compute_loss(x, w, lmbda)
            losses["total"].backward()

            # Gradient clipping (helps stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses.append({
                "total": losses["total"].item(),
                "rate": losses["rate"].item(),
                "distortion": losses["distortion"].item(),
                "mse": losses["mse"].item(),
            })

            pbar.set_postfix({
                "loss": f"{losses['total'].item():.4f}",
                "bpp": f"{losses['rate'].item():.4f}",
                "mse": f"{losses['mse'].item():.6f}",
            })

        avg_train = {
            k: np.mean([l[k] for l in train_losses])
            for k in train_losses[0]
        }

        # ── Validate ──
        val_loss_avg = None
        if epoch % val_every == 0 or epoch == epochs:
            model.eval()
            val_losses = []

            with torch.no_grad():
                for x, w in val_loader:
                    x = x.to(device)
                    w = w.to(device)
                    losses = model.compute_loss(x, w, lmbda)
                    val_losses.append({
                        "total": losses["total"].item(),
                        "rate": losses["rate"].item(),
                        "mse": losses["mse"].item(),
                    })

            avg_val = {
                k: np.mean([l[k] for l in val_losses])
                for k in val_losses[0]
            }
            val_loss_avg = avg_val["total"]
            scheduler.step(val_loss_avg)

            print(f"\n  Val loss: {avg_val['total']:.4f}  "
                  f"bpp: {avg_val['rate']:.4f}  mse: {avg_val['mse']:.6f}")

            # Save best
            if val_loss_avg < best_val_loss:
                best_val_loss = val_loss_avg
                save_path = os.path.join(
                    checkpoint_dir,
                    f"trace_coder_q{quality}_lam{lmbda}_best.pth"
                )
                torch.save(model.model.state_dict(), save_path)
                print(f"  Saved best model → {save_path}")

        log["history"].append({
            "epoch": epoch,
            "train": avg_train,
            "val": avg_val if val_loss_avg is not None else None,
        })

    # Save final model
    final_path = os.path.join(
        checkpoint_dir,
        f"trace_coder_q{quality}_lam{lmbda}_final.pth"
    )
    torch.save(model.model.state_dict(), final_path)
    print(f"\nFinal model saved → {final_path}")

    # Save training log
    log_path = os.path.join(
        checkpoint_dir,
        f"training_log_q{quality}_lam{lmbda}.json"
    )
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2, default=str)
    print(f"Training log → {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the trace coder")
    parser.add_argument("--image_dir", default=RENDERED_DIR)
    parser.add_argument("--lambda", dest="lmbda", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--rho", type=int, default=3)
    parser.add_argument("--quality", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint_dir", default=CHECKPOINT_DIR)
    args = parser.parse_args()

    print(f"Device: {args.device}")
    print(f"λ = {args.lmbda}, α = {args.alpha}, ρ = {args.rho}")

    train(
        image_dir=args.image_dir,
        lmbda=args.lmbda,
        alpha=args.alpha,
        rho=args.rho,
        quality=args.quality,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        lr=args.lr,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )
