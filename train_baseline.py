# train_baseline.py
"""
Train the static 1D conv autoencoder baseline on normal data.

Produces the "static AE, no continual learning" baseline referenced in
Proposal §5 (Baselines). This is the reference number every other method
(naive fine-tuning, full replay, QLR) will be compared against.

Usage (from the repo root):

    # MIMII — all 4 machine types, normal only
    python train_baseline.py \\
        --dataset mimii \\
        --data-root /content/drive/MyDrive/qlr-1d-anomaly/preprocessed/mimii \\
        --output-dir checkpoints/

    # SKAB — overlapping windows to boost sample count
    python train_baseline.py \\
        --dataset skab \\
        --data-root /content/drive/MyDrive/qlr-1d-anomaly/preprocessed/skab \\
        --window-size 256 --stride 64 \\
        --output-dir checkpoints/

Outputs (per dataset, under --output-dir):
    <dataset>_best.pt     — best checkpoint by val MSE
    <dataset>_final.pt    — final checkpoint after training
    <dataset>_history.json — train/val MSE per epoch + config
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split

from data.loaders import MIMIIDataset, SKABDataset
from models.autoencoder import (
    Conv1DAutoencoder,
    count_parameters,
    memory_footprint_bytes,
)


# -------------------------------------------------------------------
# Dataset construction
# -------------------------------------------------------------------

def build_dataset(args):
    """Build the appropriate normal-only Dataset for training."""

    if args.dataset == "mimii":
        ds = MIMIIDataset(
            root=args.data_root,
            normal_only=True,
            machine_types=args.machine_types,   # None → all 4 types
        )
        in_channels = 64  # mel bins
        return ds, in_channels

    if args.dataset == "skab":
        # For the QLR drift scenario we want the AE pretrained on a SINGLE
        # regime (e.g. anomaly-free) so that later regimes are genuinely
        # novel at deployment time. SKABDataset's normalization fit needs
        # anomaly-free samples to be in `files`, so when the user restricts
        # to --subsets anomaly-free the fit still succeeds (same source).
        ds = SKABDataset(
            root=args.data_root,
            window_size=args.window_size,
            stride=args.stride,
            normal_only=True,
            subsets=args.subsets,               # None → all subsets
        )
        in_channels = 8   # sensor columns
        return ds, in_channels

    raise ValueError(f"Unknown dataset: {args.dataset}")


# -------------------------------------------------------------------
# Training / validation loops
# -------------------------------------------------------------------

def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    One pass over `loader`. If `optimizer` is given, trains; else, evaluates.
    Returns mean MSE over the pass.
    """
    is_train = optimizer is not None
    model.train(is_train)

    losses = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            x = batch["data"].to(device, non_blocking=True)
            x_hat = model(x)
            loss = criterion(x_hat, x)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses.append(loss.item())

    return sum(losses) / max(len(losses), 1)


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    # ---------- Data ----------
    ds, in_channels = build_dataset(args)

    n_total = len(ds)
    n_val = max(1, int(args.val_fraction * n_total))
    n_train = n_total - n_val

    train_ds, val_ds = random_split(
        ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    # ---------- Model ----------
    model = Conv1DAutoencoder(
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        latent_channels=args.latent_channels,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    n_params = count_parameters(model)
    fp32_bytes = memory_footprint_bytes(model)

    # ---------- Header ----------
    print("=" * 70)
    print(f"Static AE baseline — {args.dataset.upper()}")
    print("=" * 70)
    print(f"Device:            {device}")
    print(f"Train / val sizes: {n_train} / {n_val}")
    print(f"In channels:       {in_channels}")
    print(f"Hidden / latent:   {args.hidden_channels} / {args.latent_channels}")
    print(f"Parameters:        {n_params:,}")
    print(f"FP32 size:         {fp32_bytes / 1024:.1f} KB  (256 KB budget)")
    print(f"Epochs:            {args.epochs}")
    print(f"Batch size:        {args.batch_size}")
    print(f"Learning rate:     {args.lr}")
    print()

    # ---------- Training loop ----------
    history = {"train_mse": [], "val_mse": []}
    best_val = float("inf")
    best_epoch = -1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"{args.dataset}_best.pt"
    final_path = out_dir / f"{args.dataset}_final.pt"
    history_path = out_dir / f"{args.dataset}_history.json"

    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_mse = run_epoch(model, train_loader, criterion, device, optimizer)
        val_mse = run_epoch(model, val_loader, criterion, device)

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)

        marker = ""
        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "in_channels": in_channels,
                    "hidden_channels": args.hidden_channels,
                    "latent_channels": args.latent_channels,
                    "epoch": epoch,
                    "val_mse": val_mse,
                    "dataset": args.dataset,
                },
                best_path,
            )
            marker = "  *best*"

        print(
            f"[epoch {epoch:3d}/{args.epochs}] "
            f"train={train_mse:.6f}  val={val_mse:.6f}{marker}"
        )

    elapsed = time.time() - start

    # ---------- Final save ----------
    torch.save(
        {
            "model_state": model.state_dict(),
            "in_channels": in_channels,
            "hidden_channels": args.hidden_channels,
            "latent_channels": args.latent_channels,
            "epoch": args.epochs,
            "val_mse": history["val_mse"][-1],
            "dataset": args.dataset,
        },
        final_path,
    )

    with open(history_path, "w") as f:
        json.dump(
            {
                "dataset": args.dataset,
                "config": vars(args),
                "n_train": n_train,
                "n_val": n_val,
                "n_parameters": n_params,
                "fp32_bytes": fp32_bytes,
                "training_time_seconds": elapsed,
                "best_val_mse": best_val,
                "best_epoch": best_epoch,
                "train_mse": history["train_mse"],
                "val_mse": history["val_mse"],
            },
            f,
            indent=2,
        )

    # ---------- Summary ----------
    print()
    print("=" * 70)
    print("Training complete")
    print("=" * 70)
    print(f"Best val MSE:      {best_val:.6f} (epoch {best_epoch})")
    print(f"Final val MSE:     {history['val_mse'][-1]:.6f}")
    print(f"Training time:     {elapsed:.1f} s  ({elapsed/60:.1f} min)")
    print(f"Best checkpoint:   {best_path}")
    print(f"Final checkpoint:  {final_path}")
    print(f"History:           {history_path}")


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train the static 1D conv AE baseline on normal data."
    )
    parser.add_argument(
        "--dataset", choices=["mimii", "skab"], required=True,
        help="Which dataset to train on.",
    )
    parser.add_argument(
        "--data-root", required=True,
        help="Path to the preprocessed dataset root (e.g. .../preprocessed/mimii).",
    )
    parser.add_argument(
        "--output-dir", default="checkpoints",
        help="Where to save checkpoints and history.",
    )

    # SKAB-only
    parser.add_argument(
        "--window-size", type=int, default=256,
        help="SKAB window size in timesteps (ignored for MIMII).",
    )
    parser.add_argument(
        "--stride", type=int, default=64,
        help="SKAB window stride (default 64 for overlapping windows during "
             "training — boosts sample count above the stride=256 non-overlapping "
             "baseline). Ignored for MIMII.",
    )
    parser.add_argument(
        "--subsets", nargs="+", default=None,
        help="SKAB: whitelist of top-level subsets to include "
             "(e.g. --subsets anomaly-free). None = all. Ignored for MIMII. "
             "Use `--subsets anomaly-free` to pretrain a drift-ready AE "
             "whose encoder has only seen the pretrain regime.",
    )

    # MIMII-only
    parser.add_argument(
        "--machine-types", nargs="+", default=None,
        choices=["fan", "pump", "slider", "valve"],
        help="MIMII: whitelist of machine types to include "
             "(e.g. --machine-types fan). None = all 4. Ignored for SKAB. "
             "Use `--machine-types fan` to pretrain a drift-ready AE whose "
             "encoder has only seen the pretrain regime.",
    )

    # Model
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--latent-channels", type=int, default=16)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()