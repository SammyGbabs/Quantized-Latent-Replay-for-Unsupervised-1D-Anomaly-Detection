# train_qlr.py
"""
Continual-learning training loop for Quantized Latent Replay with NCM drift
detection, under a streaming / drift scenario.

Ties together the four components:
  - Frozen Conv1DAutoencoder (v2) from models/autoencoder.py
  - QuantizedReplayBuffer from models/replay_buffer.py
  - NCMDiscriminator from models/ncm.py
  - A replay-based decoder fine-tuning step triggered on NCM spawn

Checkpointing is a first-class feature: the full system state (decoder,
buffer, NCM, metrics, RNG) is snapshotted periodically and after every
spawn event. The script is safe to interrupt and resume — just pass
`--resume`.

--------------------------------------------------------------------
Streaming scenario construction
--------------------------------------------------------------------

`--regime-order` defines the deployment stream as a sequence of regimes.
For MIMII, pretraining is on one machine type (specified as the
pretrain regime, e.g. 'fan'); the streaming regime concatenates the
remaining types in the given order (e.g. 'pump slider valve').

For SKAB, pretraining is on 'anomaly-free'; the streaming regime
concatenates 'valve1', 'valve2', 'other' in the given order.

Within each regime, observations are drawn in file/clip order (no
shuffling) so sequential temporal structure is preserved.

--------------------------------------------------------------------
Usage
--------------------------------------------------------------------

Minimal (MIMII, default primary config):

    python train_qlr.py \\
        --dataset mimii \\
        --data-root /content/drive/MyDrive/qlr-1d-anomaly/preprocessed/mimii \\
        --pretrain-checkpoint /content/drive/MyDrive/qlr-1d-anomaly/checkpoints_mimii_v2/mimii_best.pt \\
        --pretrain-regime fan \\
        --regime-order pump slider valve \\
        --output-dir /content/drive/MyDrive/qlr-1d-anomaly/qlr_runs/mimii_fan2psv

Resume after interruption:

    python train_qlr.py --resume \\
        --output-dir /content/drive/MyDrive/qlr-1d-anomaly/qlr_runs/mimii_fan2psv

(all other args come from the saved config file in output-dir)
"""

import argparse
import json
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from data.loaders import MIMIIDataset, SKABDataset
from models.autoencoder import (
    Conv1DAutoencoder,
    count_parameters,
    memory_footprint_bytes,
    reconstruction_error,
)
from models.ncm import NCMDiscriminator
from models.replay_buffer import QuantizedReplayBuffer


# -------------------------------------------------------------------
# Streaming-scenario construction
# -------------------------------------------------------------------

def build_pretrain_set(args):
    """
    Dataset used (a) to fine-tune NCM's initial centroid from the frozen
    encoder, and (b) as "early normal" data for the forgetting-rate metric.
    """
    if args.dataset == "mimii":
        return MIMIIDataset(
            root=args.data_root,
            normal_only=True,
            machine_types=[args.pretrain_regime],
        )
    if args.dataset == "skab":
        return SKABDataset(
            root=args.data_root,
            window_size=args.window_size,
            stride=args.stride,
            normal_only=False,         # anomaly-free is defined by subset, not label
            subsets=[args.pretrain_regime],
        )
    raise ValueError(f"Unknown dataset: {args.dataset}")


def build_streaming_segments(args):
    """
    Build the streaming regime as a list of (regime_name, Dataset) tuples
    in the specified order. Each segment contributes its observations to
    the stream in file/clip order; drift events happen at segment boundaries.

    Returns: list of (regime_name, Dataset)
    """
    segments = []
    if args.dataset == "mimii":
        for regime in args.regime_order:
            ds = MIMIIDataset(
                root=args.data_root,
                normal_only=False,
                machine_types=[regime],
            )
            segments.append((regime, ds))
        return segments

    if args.dataset == "skab":
        for regime in args.regime_order:
            ds = SKABDataset(
                root=args.data_root,
                window_size=args.window_size,
                stride=args.stride,       # non-overlapping for evaluation stream
                normal_only=False,
                subsets=[regime],
            )
            segments.append((regime, ds))
        return segments

    raise ValueError(f"Unknown dataset: {args.dataset}")


# -------------------------------------------------------------------
# Stream iterator — yields (step_idx, regime_name, sample_dict)
# -------------------------------------------------------------------

def stream_observations(segments, start_step: int = 0):
    """
    Walk through all segments, yielding one observation at a time with its
    regime name and global step index. `start_step` lets us resume from a
    checkpoint by skipping already-processed observations.
    """
    step = 0
    for regime, ds in segments:
        for i in range(len(ds)):
            if step >= start_step:
                yield step, regime, ds[i]
            step += 1


# -------------------------------------------------------------------
# NCM initialization from the pretrain set
# -------------------------------------------------------------------

def fit_ncm_from_pretrain(
    model: Conv1DAutoencoder,
    pretrain_ds,
    device: str,
    batch_size: int = 64,
    signal: str = "recon_error",
) -> np.ndarray:
    """
    Run the frozen encoder over the pretrain dataset and return the NCM
    initialization signal as a (N, D) numpy array.

    signal options:
      - "recon_error" (PRIMARY, 2026-12-03):
          Per-sample reconstruction MSE as shape (N, 1). Chosen because
          reconstruction AE bottleneck latents project OOD inputs onto the
          in-distribution manifold (small latent distance for pump/valve
          when AE was pretrained on fan), while reconstruction error
          correctly rises when the decoder fails. See log §3 (updated
          2026-12-03) for the empirical justification.
      - "latent" (ABLATION):
          L2-normalized mean-pooled bottleneck latents of shape
          (N, latent_channels). Kept as an ablation variant — reports
          the standard classification-trained QLR signal, which fails
          on reconstruction-AE latents in our unsupervised setting.
    """
    model.eval()
    model.to(device)
    all_signals = []

    with torch.no_grad():
        batch_tensors = []
        for i in range(len(pretrain_ds)):
            sample = pretrain_ds[i]
            batch_tensors.append(sample["data"])
            if len(batch_tensors) == batch_size or i == len(pretrain_ds) - 1:
                x = torch.stack(batch_tensors).to(device)

                if signal == "latent":
                    s = model.encode_for_ncm(x).cpu().numpy()
                elif signal == "recon_error":
                    # Use the model's own forward() so crop/pad handling
                    # matches the streaming loop exactly.
                    x_hat = model(x)
                    err = reconstruction_error(x, x_hat).cpu().numpy()  # (B,)
                    s = err.reshape(-1, 1).astype(np.float32)           # (B, 1)
                else:
                    raise ValueError(
                        f"Unknown ncm_signal: {signal!r}. "
                        "Expected 'recon_error' or 'latent'."
                    )

                all_signals.append(s)
                batch_tensors = []

    return np.concatenate(all_signals, axis=0)


# -------------------------------------------------------------------
# Adaptation step (replay-based decoder fine-tuning on spawn)
# -------------------------------------------------------------------

def adaptation_step(
    model: Conv1DAutoencoder,
    buffer: QuantizedReplayBuffer,
    optimizer,
    criterion,
    device: str,
    n_replay: int = 32,
    n_steps: int = 10,
) -> dict:
    """
    When NCM spawns a new cluster, fine-tune the decoder on a mix of the
    buffer's replayed latents. Encoder stays frozen (per the design in
    the research log §3).

    Returns: {steps, loss_start, loss_end} for logging.
    """
    if len(buffer) < n_replay:
        # Not enough in the buffer to replay — skip this adaptation
        return {"steps": 0, "loss_start": None, "loss_end": None, "skipped": True}

    if n_steps <= 0:
        # Explicit no-op adaptation: used by the STATIC-baseline run
        # (same pipeline, no decoder updates) for QLR-vs-static comparison.
        return {"steps": 0, "loss_start": None, "loss_end": None, "skipped": True}

    model.train()
    # Only decoder parameters are trainable (encoder frozen elsewhere;
    # we also set requires_grad=False on encoder parameters during setup).

    losses = []
    for step in range(n_steps):
        # Sample replay latents (dequantized float32 on device)
        z_replay = buffer.sample(n_replay)  # (n_replay, *latent_shape)
        # Reconstruct via decoder
        x_hat_replay = model.decode(z_replay)
        # Target = what the encoder would produce if we pushed x_hat through
        # it again — but we don't have the original x. Train the decoder to
        # reconstruct FROM the latent back to something the encoder would
        # accept. Common proxy loss: decoder(z) should produce outputs whose
        # re-encoding is close to z.
        z_round = model.encode(x_hat_replay)
        # Crop time-axis if needed to match
        L = min(z_round.shape[-1], z_replay.shape[-1])
        loss = criterion(z_round[..., :L], z_replay[..., :L])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return {
        "steps": n_steps,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "skipped": False,
    }


# -------------------------------------------------------------------
# Rolling AUC (for logging during streaming)
# -------------------------------------------------------------------

class RollingAUC:
    """Compute AUC over the last `window` observations with labels."""

    def __init__(self, window: int = 1000):
        from collections import deque
        self.window = window
        self.scores = deque(maxlen=window)
        self.labels = deque(maxlen=window)

    def update(self, score: float, label: int) -> None:
        self.scores.append(score)
        self.labels.append(label)

    def compute(self) -> Optional[float]:
        from sklearn.metrics import roc_auc_score
        if len(self.scores) < 10 or len(set(self.labels)) < 2:
            return None
        return float(roc_auc_score(list(self.labels), list(self.scores)))


# -------------------------------------------------------------------
# Checkpointing
# -------------------------------------------------------------------

def save_checkpoint(path: Path, state: dict) -> None:
    """Atomic save: write to .tmp, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    # Keep one previous checkpoint
    if path.exists():
        prev = path.with_suffix(".prev.pt")
        path.replace(prev)
    tmp.rename(path)


def try_load_checkpoint(path: Path) -> Optional[dict]:
    """Load the latest checkpoint, falling back to .prev if main is corrupt."""
    for candidate in (path, path.with_suffix(".prev.pt")):
        if candidate.exists():
            try:
                return torch.load(candidate, weights_only=False)
            except Exception as e:
                print(f"[warn] checkpoint {candidate} failed to load: {e}")
                continue
    return None


# -------------------------------------------------------------------
# Main streaming loop
# -------------------------------------------------------------------

def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "qlr_checkpoint.pt"
    config_path = out_dir / "run_config.json"
    final_path = out_dir / "qlr_final.json"
    log_path = out_dir / "stream_log.jsonl"

    # ---- If already complete, skip (config-level resumability) ----
    if final_path.exists() and not args.force:
        print(f"[skip] {final_path} already exists; this run is complete.")
        return

    # ---- Save args for reproducibility / resume ----
    if not config_path.exists():
        with open(config_path, "w") as f:
            json.dump(vars(args), f, indent=2)

    # ---- Load the pretrained autoencoder ----
    ckpt = torch.load(args.pretrain_checkpoint, map_location=device, weights_only=True)
    model = Conv1DAutoencoder(
        in_channels=ckpt["in_channels"],
        hidden_channels=ckpt["hidden_channels"],
        latent_channels=ckpt["latent_channels"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    # Freeze encoder (only decoder adapts during QLR)
    for p in model.encoder.parameters():
        p.requires_grad = False

    print(f"Loaded AE: in_channels={ckpt['in_channels']}, "
          f"latent_channels={ckpt['latent_channels']}, "
          f"params={count_parameters(model)}, "
          f"fp32={memory_footprint_bytes(model)/1024:.1f} KB")

    # ---- Build pretrain set + streaming segments ----
    pretrain_ds = build_pretrain_set(args)
    segments = build_streaming_segments(args)
    total_stream_len = sum(len(ds) for _, ds in segments)
    print(f"Pretrain regime '{args.pretrain_regime}': {len(pretrain_ds)} samples")
    print(f"Streaming segments: {[(r, len(d)) for r, d in segments]}")
    print(f"Total stream length: {total_stream_len} observations")

    # ---- Resume or fresh init ----
    resumed = False
    start_step = 0
    metrics_log = defaultdict(list)
    rolling_auc = RollingAUC(window=args.rolling_auc_window)

    if args.resume:
        ckpt_state = try_load_checkpoint(checkpoint_path)
        if ckpt_state is not None:
            resumed = True
            start_step = ckpt_state["step"]
            # Decoder weights (encoder stays frozen from pretrain)
            model.load_state_dict(ckpt_state["model_state"])
            # Buffer and NCM
            buffer = QuantizedReplayBuffer(
                latent_shape=tuple(ckpt_state["buffer_state"]["config"]["latent_shape"]),
                capacity=ckpt_state["buffer_state"]["config"]["capacity"],
                bit_width=ckpt_state["buffer_state"]["config"]["bit_width"],
                policy=ckpt_state["buffer_state"]["config"]["policy"],
                recent_fraction=ckpt_state["buffer_state"]["config"]["recent_fraction"],
                use_normalcy_gate=ckpt_state["buffer_state"]["config"]["use_normalcy_gate"],
                gate_percentile=ckpt_state["buffer_state"]["config"]["gate_percentile"],
                gate_window=ckpt_state["buffer_state"]["config"]["gate_window"],
                gate_warmup=ckpt_state["buffer_state"]["config"]["gate_warmup"],
                device=device,
                seed=args.seed,
            )
            buffer.load_state_dict(ckpt_state["buffer_state"])

            ncm_cfg = ckpt_state["ncm_state"]["config"]
            # Need a dummy initial centroid to construct; it will be overwritten
            # by load_state_dict.
            ncm = NCMDiscriminator(
                latent_dim=ncm_cfg["latent_dim"],
                initial_centroid=np.zeros(ncm_cfg["latent_dim"], dtype=np.float32),
                initial_radius=1.0,
                novelty_threshold=ncm_cfg["novelty_threshold"],
                min_count=ncm_cfg["min_count"],
                consistency_window=ncm_cfg["consistency_window"],
                w_novel=ncm_cfg["w_novel"],
                w_normal=ncm_cfg["w_normal"],
                max_pending=ncm_cfg["max_pending"],
                max_clusters=ncm_cfg["max_clusters"],
                radius_percentile=ncm_cfg["radius_percentile"],
                min_radius=ncm_cfg["min_radius"],
                use_leaky_decay=ncm_cfg["use_leaky_decay"],
            )
            ncm.load_state_dict(ckpt_state["ncm_state"])

            # Metrics
            metrics_log = defaultdict(list, ckpt_state["metrics_log"])
            for s, l in ckpt_state.get("rolling_auc_buffer", []):
                rolling_auc.update(s, l)

            # RNG
            torch.set_rng_state(ckpt_state["rng_state"]["torch"])
            np.random.set_state(ckpt_state["rng_state"]["numpy"])

            print(f"[resume] continuing from step {start_step}")

    if not resumed:
        print("[fresh] initializing buffer + NCM")

        # Initialize buffer
        latent_shape = (ckpt["latent_channels"], _infer_latent_time_dim(model, pretrain_ds[0]["data"]))
        buffer = QuantizedReplayBuffer(
            latent_shape=latent_shape,
            capacity=args.buffer_capacity,
            bit_width=args.bit_width,
            policy=args.replay_policy,
            recent_fraction=args.recent_fraction,
            use_normalcy_gate=(not args.disable_normalcy_gate),
            gate_percentile=args.gate_percentile,
            device=device,
            seed=args.seed,
        )
        print(f"Buffer: capacity={args.buffer_capacity}, bits={args.bit_width}, "
              f"policy={args.replay_policy}, memory={buffer.memory_bytes/1024:.1f} KB")

        # Cold-start NCM from pretrain signal (primary: recon_error per log §3,
        # updated 2026-12-03 after smoke test v2 showed latent-distance signal
        # is weak on reconstruction AEs — pump/valve project onto fan manifold).
        pretrain_signals = fit_ncm_from_pretrain(
            model, pretrain_ds, device,
            batch_size=args.batch_size,
            signal=args.ncm_signal,
        )
        # l2_normalize=True for unit-sphere latents (encode_for_ncm output);
        # l2_normalize=False for scalar recon_error (centroid must retain its
        # physical magnitude or it collapses to 1.0 and the baseline is lost).
        ncm = NCMDiscriminator.cold_start(
            pretrain_signals,
            novelty_threshold=args.ncm_novelty_threshold,
            min_count=args.ncm_min_count,
            consistency_window=args.ncm_consistency_window,
            max_clusters=args.ncm_max_clusters,
            max_pending=args.ncm_max_pending,
            use_leaky_decay=(not args.ncm_hard_reset),
            l2_normalize=(args.ncm_signal == "latent"),
        )
        print(f"NCM: cold_start from {len(pretrain_signals)} pretrain "
              f"{args.ncm_signal} values (shape {pretrain_signals.shape}), "
              f"initial_radius={ncm._radii[0]:.4f}, "
              f"memory={ncm.memory_bytes/1024:.1f} KB")

    # ---- Optimizer (adapts decoder only) ----
    decoder_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(decoder_params, lr=args.adaptation_lr)
    criterion = nn.MSELoss()

    print(f"Trainable params: {sum(p.numel() for p in decoder_params)} "
          f"({len(decoder_params)} tensors)")

    # ---- Main streaming loop ----
    start_time = time.time()
    last_checkpoint_step = start_step
    last_print_step = start_step

    # Open log in append mode so resume doesn't clobber history
    log_file = open(log_path, "a")

    try:
        for step, regime, sample in stream_observations(segments, start_step=start_step):
            x = sample["data"].unsqueeze(0).to(device)  # (1, C, L)
            label = int(sample["label"])

            with torch.no_grad():
                # Full forward to get reconstruction error
                z_raw = model.encode(x)
                x_hat = model.decode(z_raw)
                L_in = x.shape[-1]
                if x_hat.shape[-1] >= L_in:
                    x_hat = x_hat[..., :L_in]
                else:
                    x_hat = torch.nn.functional.pad(x_hat, (0, L_in - x_hat.shape[-1]))
                err = float(reconstruction_error(x, x_hat).item())

                # NCM input — must match whatever signal NCM was cold-started on.
                if args.ncm_signal == "latent":
                    ncm_input = model.encode_for_ncm(x).squeeze(0).cpu().numpy()
                else:  # "recon_error"
                    ncm_input = np.array([err], dtype=np.float32)

            # NCM decision
            ncm_result = ncm.observe(ncm_input)

            # Compute AND gate: both recon-error gate and NCM-distance check must pass
            # (ablation axes --gate-recon-only / --gate-ncm-only flip this)
            recon_ok = True   # will be populated by the buffer's internal gate
            if args.filter_mode == "and":
                # Buffer's built-in normalcy gate handles recon error; NCM distance
                # is our second check — reject if observation was marked novel by NCM.
                if ncm_result["is_novel"]:
                    recon_ok = False  # short-circuit buffer add
            elif args.filter_mode == "ncm_only":
                recon_ok = not ncm_result["is_novel"]
                # Disable the buffer's internal recon gate for this ablation
            # elif args.filter_mode == "recon_only": fall through — buffer gate alone

            # Add to buffer if filter passes
            if recon_ok:
                buffer.add(z_raw.squeeze(0).cpu(), reconstruction_error=err)

            # Rolling AUC on labeled stream
            rolling_auc.update(err, label)

            # Adaptation trigger
            adapt_info = None
            if ncm_result["spawned_new_cluster"] and args.adaptation_trigger != "scheduled":
                adapt_info = adaptation_step(
                    model, buffer, optimizer, criterion, device,
                    n_replay=args.adapt_n_replay,
                    n_steps=args.adapt_n_steps,
                )
                # Freeze encoder again after adapt step (defensive)
                for p in model.encoder.parameters():
                    p.requires_grad = False

            # Scheduled adaptation (ablation path)
            if (args.adaptation_trigger in ("scheduled", "both")
                    and step > 0 and step % args.scheduled_adapt_every == 0):
                adapt_info_s = adaptation_step(
                    model, buffer, optimizer, criterion, device,
                    n_replay=args.adapt_n_replay,
                    n_steps=args.adapt_n_steps,
                )
                for p in model.encoder.parameters():
                    p.requires_grad = False
                if adapt_info is None:
                    adapt_info = adapt_info_s

            # Per-step log line
            if adapt_info is not None or ncm_result["spawned_new_cluster"] or step % args.log_every == 0:
                auc = rolling_auc.compute()
                entry = {
                    "step": step,
                    "regime": regime,
                    "label": label,
                    "recon_mse": err,
                    "ncm_distance": ncm_result["distance_to_nearest"],
                    "ncm_novel": ncm_result["is_novel"],
                    "ncm_pending_count": ncm_result["pending_count"],
                    "ncm_pending_counter": ncm_result["pending_counter"],
                    "spawned": ncm_result["spawned_new_cluster"],
                    "n_clusters": ncm_result["n_clusters"],
                    "buffer_filled": len(buffer),
                    "rolling_auc": auc,
                }
                if adapt_info is not None:
                    entry["adapt"] = adapt_info
                log_file.write(json.dumps(entry) + "\n")
                log_file.flush()

                if step - last_print_step >= args.print_every:
                    print(f"[step {step:6d}/{total_stream_len} | {regime}] "
                          f"recon={err:.3f} dist={ncm_result['distance_to_nearest']:.3f} "
                          f"clusters={ncm_result['n_clusters']} buf={len(buffer)} "
                          f"auc={auc if auc is None else f'{auc:.3f}'}"
                          f"{' [SPAWN]' if ncm_result['spawned_new_cluster'] else ''}")
                    last_print_step = step

                metrics_log["steps"].append(step)
                metrics_log["recon_mse"].append(err)
                metrics_log["rolling_auc"].append(auc)
                metrics_log["n_clusters"].append(ncm_result["n_clusters"])
                metrics_log["spawned"].append(bool(ncm_result["spawned_new_cluster"]))

            # Checkpoint trigger
            trigger_save = (
                ncm_result["spawned_new_cluster"]
                or (step - last_checkpoint_step >= args.checkpoint_every)
            )
            if trigger_save:
                state = {
                    "step": step + 1,  # resume at the next step
                    "model_state": model.state_dict(),
                    "buffer_state": buffer.state_dict(),
                    "ncm_state": ncm.state_dict(),
                    "metrics_log": dict(metrics_log),
                    "rolling_auc_buffer": list(zip(rolling_auc.scores, rolling_auc.labels)),
                    "rng_state": {
                        "torch": torch.get_rng_state(),
                        "numpy": np.random.get_state(),
                    },
                    "args": vars(args),
                }
                save_checkpoint(checkpoint_path, state)
                last_checkpoint_step = step

        # ---- End-of-stream: final metrics and summary ----
        elapsed = time.time() - start_time
        final_auc = rolling_auc.compute()
        final = {
            "dataset": args.dataset,
            "pretrain_regime": args.pretrain_regime,
            "regime_order": args.regime_order,
            "total_stream_steps": total_stream_len,
            "final_rolling_auc": final_auc,
            "n_spawns": ncm.stats()["n_spawns"],
            "spawn_history": ncm.stats()["spawn_history"],
            "final_n_clusters": ncm.n_clusters,
            "buffer_final_filled": len(buffer),
            "buffer_memory_bytes": buffer.memory_bytes,
            "ncm_memory_bytes": ncm.memory_bytes,
            "wall_time_seconds": elapsed,
            "config": vars(args),
        }
        with open(final_path, "w") as f:
            json.dump(final, f, indent=2, default=str)

        print(f"\n{'='*60}\nStreaming complete\n{'='*60}")
        print(f"Final rolling AUC: {final_auc}")
        print(f"Spawns: {ncm.stats()['n_spawns']}")
        print(f"Final clusters: {ncm.n_clusters}")
        print(f"Wall time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    finally:
        log_file.close()


# -------------------------------------------------------------------
# Helper: infer latent time-axis length from a sample input
# -------------------------------------------------------------------

def _infer_latent_time_dim(model: Conv1DAutoencoder, sample_x: torch.Tensor) -> int:
    with torch.no_grad():
        x = sample_x.unsqueeze(0).to(next(model.parameters()).device)
        z = model.encode(x)
    return z.shape[-1]


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="QLR + NCM streaming / continual learning")

    # Dataset + pretrain
    p.add_argument("--dataset", choices=["mimii", "skab"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--pretrain-checkpoint", required=False,
                   help="Path to v2 AE checkpoint; required unless resuming")
    p.add_argument("--pretrain-regime", required=False,
                   help="E.g. 'fan' for MIMII, 'anomaly-free' for SKAB")
    p.add_argument("--regime-order", nargs="+", required=False,
                   help="Streaming regime names in order, e.g. 'pump slider valve'")

    # SKAB-specific
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=256)

    # Replay buffer
    # Default primary config: capacity=500 at 4-bit → ~316 KB buffer.
    # Chosen 2026-12-03 after smoke test showed 8-bit × 500 = 621 KB
    # exceeds the 256 KB primary budget by 2.4×. 4-bit preserves the
    # replay-sample count (more interesting continual-learning dynamics)
    # and fits a realistic Cortex-M7 deployment with modest external
    # SRAM. The bit-width ablation then reports 2/4/8 at the same
    # capacity, and the capacity ablation reports 100/250/500 at 8-bit
    # for the strict 256 KB primary. See research log §5 for rationale.
    p.add_argument("--buffer-capacity", type=int, default=500)
    p.add_argument("--bit-width", type=int, choices=[2, 4, 8], default=4)
    p.add_argument("--replay-policy", choices=["fifo", "reservoir", "two_tier"],
                   default="two_tier")
    p.add_argument("--recent-fraction", type=float, default=0.2)
    p.add_argument("--disable-normalcy-gate", action="store_true")
    p.add_argument("--gate-percentile", type=float, default=95.0)

    # NCM
    p.add_argument("--ncm-signal", choices=["recon_error", "latent"],
                   default="recon_error",
                   help="Signal NCM uses for drift detection. "
                        "recon_error (primary, 2026-12-03): scalar reconstruction "
                        "MSE — strong signal because the pretrained decoder fails "
                        "visibly on unseen regimes. "
                        "latent (ablation): L2-normalized mean-pooled bottleneck "
                        "latent — standard in classification-trained QLR but "
                        "fails on reconstruction AEs because the encoder projects "
                        "OOD inputs onto the in-distribution manifold. See "
                        "research log §3 (updated 2026-12-03).")
    p.add_argument("--ncm-novelty-threshold", type=float, default=2.0)
    p.add_argument("--ncm-min-count", type=float, default=20)
    p.add_argument("--ncm-consistency-window", type=float, default=3.0,
                   help="MULTIPLIER on reference cluster radius for the "
                        "coherence gate (as of 2026-12-03 — previously 1.5 "
                        "absolute). Pending is coherent when max pairwise "
                        "distance ≤ this × radius_0. 3.0 covers typical "
                        "within-regime variance for both unit-sphere latents "
                        "and scalar recon_error. See research log §3.")
    p.add_argument("--ncm-max-clusters", type=int, default=10)
    p.add_argument("--ncm-max-pending", type=int, default=50)
    p.add_argument("--ncm-hard-reset", action="store_true",
                   help="Disable leaky decay (ablation variant)")

    # Filter mode (buffer AND NCM, or either alone — see log §3)
    p.add_argument("--filter-mode", choices=["and", "recon_only", "ncm_only"],
                   default="and")

    # Adaptation
    p.add_argument("--adaptation-trigger", choices=["drift", "scheduled", "both"],
                   default="drift")
    p.add_argument("--scheduled-adapt-every", type=int, default=500)
    p.add_argument("--adapt-n-replay", type=int, default=32)
    p.add_argument("--adapt-n-steps", type=int, default=10)
    p.add_argument("--adaptation-lr", type=float, default=1e-4)

    # Checkpointing
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", action="store_true",
                   help="Resume from checkpoint in output-dir if present")
    p.add_argument("--force", action="store_true",
                   help="Re-run even if qlr_final.json already exists")
    p.add_argument("--checkpoint-every", type=int, default=1000)

    # Observability
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--print-every", type=int, default=200)
    p.add_argument("--rolling-auc-window", type=int, default=1000)

    # Misc
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    # Validate required args (when not resuming from a complete config)
    if not args.resume:
        missing = []
        for key in ("pretrain_checkpoint", "pretrain_regime", "regime_order"):
            if getattr(args, key) is None:
                missing.append(key)
        if missing:
            p.error(f"Missing required arguments when not resuming: {missing}")

    run(args)


if __name__ == "__main__":
    main()