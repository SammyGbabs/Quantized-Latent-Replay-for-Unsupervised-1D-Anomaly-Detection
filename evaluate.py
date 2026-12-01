# evaluate.py
"""
Evaluate a trained static AE baseline on the FULL dataset (normal + abnormal).

This script answers the question the training script doesn't:
  "Does reconstruction error actually separate normal from abnormal?"

The answer is ROC-AUC with per-sample reconstruction MSE as the score and
ground-truth labels as targets. Without this, a low training MSE tells us
the AE reconstructs normal data well but says nothing about anomaly
detection quality.

Usage (from the repo root):

    python evaluate.py \\
        --dataset mimii \\
        --checkpoint /content/drive/MyDrive/qlr-1d-anomaly/checkpoints/mimii_best.pt \\
        --data-root /content/drive/MyDrive/qlr-1d-anomaly/preprocessed/mimii \\
        --output-dir /content/drive/MyDrive/qlr-1d-anomaly/eval_results

    python evaluate.py \\
        --dataset skab \\
        --checkpoint /content/drive/MyDrive/qlr-1d-anomaly/checkpoints/skab_best.pt \\
        --data-root /content/drive/MyDrive/qlr-1d-anomaly/preprocessed/skab \\
        --output-dir /content/drive/MyDrive/qlr-1d-anomaly/eval_results

Outputs (per dataset, under --output-dir):
    <dataset>_metrics.json — overall AUC, per-group AUC, MSE distribution stats
    <dataset>_scores.npz   — per-sample scores + labels + groups + (opt) embeddings

Note on SKAB stride: defaults to 256 (NON-overlapping) for evaluation.
This differs from training (stride=64 overlapping) — see the design log
for the documented train/eval asymmetry.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data.loaders import MIMIIDataset, SKABDataset
from models.autoencoder import Conv1DAutoencoder, reconstruction_error


# -------------------------------------------------------------------
# Setup
# -------------------------------------------------------------------

def build_eval_dataset(args):
    """
    Build a dataset including BOTH normal and abnormal samples.
    Returns (dataset, in_channels, group_key).
    """
    if args.dataset == "mimii":
        ds = MIMIIDataset(root=args.data_root, normal_only=False)
        return ds, 64, "machine_type"

    if args.dataset == "skab":
        ds = SKABDataset(
            root=args.data_root,
            window_size=args.window_size,
            stride=args.stride,
            normal_only=False,
        )
        return ds, 8, "subset"

    raise ValueError(f"Unknown dataset: {args.dataset}")


def load_model(checkpoint_path):
    """Load trained AE from checkpoint; return (model, ckpt_info)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = Conv1DAutoencoder(
        in_channels=ckpt["in_channels"],
        hidden_channels=ckpt["hidden_channels"],
        latent_channels=ckpt["latent_channels"],
    )
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


# -------------------------------------------------------------------
# Inference
# -------------------------------------------------------------------

def run_inference(model, loader, device, group_key, save_embeddings=False):
    """
    Run the frozen AE over the full dataset.
    Returns: scores, labels, groups, embeddings (or None).
    """
    model.eval()
    model.to(device)

    all_scores = []
    all_labels = []
    all_groups = []
    all_embeddings = [] if save_embeddings else None

    with torch.no_grad():
        for batch in loader:
            x = batch["data"].to(device, non_blocking=True)

            # Encode + decode manually so we can tap the latent `z` for embeddings.
            # Replicates Conv1DAutoencoder.forward() including the length crop.
            z = model.encode(x)
            x_hat = model.decode(z)

            L_in = x.shape[-1]
            if x_hat.shape[-1] >= L_in:
                x_hat = x_hat[..., :L_in]
            else:
                x_hat = torch.nn.functional.pad(x_hat, (0, L_in - x_hat.shape[-1]))

            # Per-sample MSE = the anomaly score.
            errs = reconstruction_error(x, x_hat).cpu().numpy()
            all_scores.append(errs)

            # Labels (int tensor via default collate).
            labels = batch["label"]
            if isinstance(labels, torch.Tensor):
                labels = labels.tolist()
            all_labels.extend(labels)

            # Groups (list of strings via default collate).
            all_groups.extend(batch[group_key])

            # Mean-pool across latent's time axis → fixed-size per-sample vector.
            # Useful for later NCM centroid work; small enough to save alongside scores.
            if save_embeddings:
                emb = z.mean(dim=-1).cpu().numpy()  # (B, latent_channels)
                all_embeddings.append(emb)

    scores = np.concatenate(all_scores)
    labels = np.array(all_labels, dtype=np.int64)
    groups = np.array(all_groups)
    embeddings = np.concatenate(all_embeddings) if save_embeddings else None

    return scores, labels, groups, embeddings


# -------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------

def _dist_stats(a: np.ndarray) -> dict:
    if len(a) == 0:
        return {}
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "p05": float(np.percentile(a, 5)),
        "median": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def compute_metrics(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    """
    Overall AUC, per-group AUC, and MSE distribution stats for normal vs abnormal.
    """
    results = {}

    # Overall AUC
    if len(np.unique(labels)) < 2:
        results["overall_auc"] = None
    else:
        results["overall_auc"] = float(roc_auc_score(labels, scores))

    # Per-group AUC
    results["per_group_auc"] = {}
    for g in sorted(np.unique(groups).tolist()):
        mask = groups == g
        g_labels = labels[mask]
        g_scores = scores[mask]
        if len(np.unique(g_labels)) < 2:
            # Only one class present in this group → AUC undefined
            results["per_group_auc"][str(g)] = {
                "auc": None,
                "n_normal": int((g_labels == 0).sum()),
                "n_abnormal": int((g_labels == 1).sum()),
            }
        else:
            results["per_group_auc"][str(g)] = {
                "auc": float(roc_auc_score(g_labels, g_scores)),
                "n_normal": int((g_labels == 0).sum()),
                "n_abnormal": int((g_labels == 1).sum()),
            }

    # MSE distributions
    results["normal_mse_dist"] = _dist_stats(scores[labels == 0])
    results["abnormal_mse_dist"] = _dist_stats(scores[labels == 1])

    return results


# -------------------------------------------------------------------
# Reporting
# -------------------------------------------------------------------

def print_results(results, dataset_name, n_samples, ckpt):
    print()
    print("=" * 72)
    print(f"Evaluation — {dataset_name.upper()}")
    print("=" * 72)
    print(f"Checkpoint:     epoch {ckpt['epoch']}, val MSE {ckpt['val_mse']:.6f}")
    print(f"Total samples:  {n_samples}")
    print()

    if results["overall_auc"] is None:
        print("Overall AUC:    N/A (only one class present)")
    else:
        print(f"Overall AUC:    {results['overall_auc']:.4f}")

    print()
    print("Per-group AUC:")
    print(f"  {'group':20s}  {'AUC':>8s}  {'n_normal':>10s}  {'n_abnormal':>12s}")
    print(f"  {'-'*20}  {'-'*8}  {'-'*10}  {'-'*12}")
    for g, info in results["per_group_auc"].items():
        auc_str = f"{info['auc']:.4f}" if info["auc"] is not None else "N/A"
        print(f"  {g:20s}  {auc_str:>8s}  {info['n_normal']:>10d}  {info['n_abnormal']:>12d}")

    print()
    print("Reconstruction MSE distribution:")
    n = results["normal_mse_dist"]
    a = results["abnormal_mse_dist"]
    print(f"                {'normal':>14s}  {'abnormal':>14s}")
    for key in ["n", "mean", "std", "min", "p05", "median", "p95", "max"]:
        if key == "n":
            n_val = f"{n.get('n', '-')}"
            a_val = f"{a.get('n', '-')}"
        else:
            n_val = f"{n[key]:.4f}" if key in n else "-"
            a_val = f"{a[key]:.4f}" if key in a else "-"
        print(f"  {key:12s}  {n_val:>14s}  {a_val:>14s}")

    # Directional sanity check — if normal > abnormal, the detector is inverted.
    if "mean" in n and "mean" in a:
        print()
        gap = a["mean"] - n["mean"]
        if gap > 0:
            print(f"  Abnormal mean exceeds normal by {gap:.4f} — expected direction.")
        else:
            print(f"  WARNING: normal mean exceeds abnormal by {-gap:.4f}.")
            print(f"  Detector may be inverted or AE has not learned useful features.")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained static AE baseline on the full dataset."
    )
    parser.add_argument("--dataset", choices=["mimii", "skab"], required=True)
    parser.add_argument("--checkpoint", required=True,
                        help="Path to <dataset>_best.pt (or _final.pt).")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="eval_results")

    # SKAB-only
    parser.add_argument(
        "--window-size", type=int, default=256,
        help="SKAB window size (ignored for MIMII).",
    )
    parser.add_argument(
        "--stride", type=int, default=256,
        help="SKAB window stride. Default 256 (non-overlapping) — matches "
             "the eval convention in the design log (training uses stride=64).",
    )

    # Inference
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--save-embeddings", action="store_true",
        help="Also save mean-pooled encoder embeddings per sample "
             "(for later NCM / drift-discriminator work).",
    )

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------- Load model ----------
    model, ckpt = load_model(args.checkpoint)

    # ---------- Build full dataset ----------
    ds, in_channels, group_key = build_eval_dataset(args)

    assert in_channels == ckpt["in_channels"], (
        f"Dataset in_channels ({in_channels}) doesn't match checkpoint "
        f"({ckpt['in_channels']}). Checkpoint may be from the wrong dataset."
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    print(f"Device:         {device}")
    print(f"Running inference on {len(ds)} samples...")

    # ---------- Inference ----------
    scores, labels, groups, embeddings = run_inference(
        model, loader, device, group_key,
        save_embeddings=args.save_embeddings,
    )

    # ---------- Metrics ----------
    results = compute_metrics(scores, labels, groups)
    print_results(results, args.dataset, len(ds), ckpt)

    # ---------- Save ----------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / f"{args.dataset}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "dataset": args.dataset,
                "checkpoint": str(args.checkpoint),
                "checkpoint_epoch": int(ckpt["epoch"]),
                "checkpoint_val_mse": float(ckpt["val_mse"]),
                "n_samples": int(len(ds)),
                "eval_config": {
                    "window_size": args.window_size if args.dataset == "skab" else None,
                    "stride": args.stride if args.dataset == "skab" else None,
                },
                "results": results,
            },
            f,
            indent=2,
        )

    scores_path = out_dir / f"{args.dataset}_scores.npz"
    save_kwargs = {"scores": scores, "labels": labels, "groups": groups}
    if embeddings is not None:
        save_kwargs["embeddings"] = embeddings
    np.savez(scores_path, **save_kwargs)

    print()
    print(f"Metrics saved to:  {metrics_path}")
    print(f"Scores saved to:   {scores_path}")
    if embeddings is not None:
        print(f"  (embeddings included: shape {embeddings.shape})")


if __name__ == "__main__":
    main()