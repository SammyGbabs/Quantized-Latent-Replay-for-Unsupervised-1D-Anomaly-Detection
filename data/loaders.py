# data/loaders.py
"""
PyTorch Datasets for the preprocessed MIMII and SKAB .pt files.

Both datasets return samples as dicts with a common contract:

    {
        "data":  torch.FloatTensor of shape (channels, length),
        "label": int,  # 0 = normal, 1 = anomalous
        ...dataset-specific metadata...
    }

Typical use (training the static autoencoder baseline on normal data):

    from torch.utils.data import DataLoader
    from data.loaders import MIMIIDataset, SKABDataset

    ds = MIMIIDataset(
        root="/content/drive/MyDrive/qlr-1d-anomaly/preprocessed/mimii",
        normal_only=True,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=2)

    for batch in loader:
        x = batch["data"]          # (32, 64, 313)
        # train step...
"""

from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
from torch.utils.data import Dataset


# -------------------------------------------------------------------
# MIMII — one clip per .pt file, per-clip label
# -------------------------------------------------------------------

class MIMIIDataset(Dataset):
    """
    One sample = one preprocessed MIMII clip.

    Expected on-disk layout (produced by preprocess.py):
        <root>/<machine_type>/<machine_id>/<normal|abnormal>/*.pt

    Each .pt is a dict with at least:
        - "data":         (n_mels, n_frames)  float32   e.g. (64, 313)
        - "anomaly":      0-d long tensor     0 or 1
        - "machine_type": str                  e.g. "fan"
        - "machine_id":   str                  e.g. "id_00"

    Args:
        root: path to the preprocessed MIMII folder on Drive.
        normal_only: if True, yields only normal clips (for training the AE).
        machine_types: optional whitelist, e.g. ["fan", "pump"]. None = all.
        machine_ids:   optional whitelist, e.g. ["id_00", "id_02"]. None = all.
        transform:     optional callable applied to the data tensor before return.
    """

    def __init__(
        self,
        root,
        normal_only: bool = False,
        machine_types: Optional[Sequence[str]] = None,
        machine_ids: Optional[Sequence[str]] = None,
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.transform = transform

        if not self.root.exists():
            raise FileNotFoundError(f"MIMII root not found: {self.root}")

        all_paths = sorted(self.root.rglob("*.pt"))

        if not all_paths:
            raise FileNotFoundError(f"No .pt files found under {self.root}")

        # Filter by machine_type / machine_id / normal-only
        # based purely on directory names — avoids loading every .pt on init.
        kept = []
        for p in all_paths:
            parts = p.relative_to(self.root).parts
            if len(parts) < 4:
                # not the expected <m_type>/<m_id>/<label_dir>/<file> shape
                continue
            m_type, m_id, label_dir = parts[0], parts[1], parts[2]

            if machine_types is not None and m_type not in machine_types:
                continue
            if machine_ids is not None and m_id not in machine_ids:
                continue
            if normal_only and label_dir != "normal":
                continue

            kept.append(p)

        if not kept:
            raise RuntimeError(
                "No MIMII samples match the given filters "
                f"(normal_only={normal_only}, machine_types={machine_types}, "
                f"machine_ids={machine_ids})"
            )

        self.paths = kept

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.paths[idx]
        sample = torch.load(path, weights_only=True)

        data = sample["data"]
        if self.transform is not None:
            data = self.transform(data)

        return {
            "data": data,
            "label": int(sample["anomaly"]),
            "machine_type": sample["machine_type"],
            "machine_id": sample["machine_id"],
            "path": str(path),
        }


# -------------------------------------------------------------------
# SKAB — one run per .pt file, per-timestep labels → cut into windows
# -------------------------------------------------------------------

class SKABDataset(Dataset):
    """
    One sample = one fixed-length window from a SKAB run.

    SKAB runs are variable-length multivariate sensor streams. We cut them
    into fixed windows of shape (n_sensors, window_size) so the model sees
    a consistent input. Per-window label = 1 if ANY timestep in the window
    is anomalous, else 0.

    Expected on-disk layout (produced by preprocess.py):
        <root>/<subset>/<run>.pt
        e.g. <root>/valve1/3.pt, <root>/anomaly-free/anomaly-free.pt

    Each .pt is a dict with at least:
        - "data":    (n_sensors, n_timesteps)  float32
        - "anomaly": (n_timesteps,) long tensor OR None (for anomaly-free runs)

    SKAB is small (~35 files, tens of MB), so every file is loaded into RAM
    at init to keep __getitem__ fast.

    Per-channel standardization (`normalize=True`):
        SKAB sensor columns are in native physical units with wildly different
        scales (temperature °C vs voltage V vs flow rate), which causes MSE
        to be dominated by whichever channel has the largest range. We fit
        per-channel mean/std on the `anomaly-free` subset only (unambiguously
        normal, no leakage from windows that will later be labelled abnormal)
        and apply (x - mean) / std in __getitem__. The computed stats are
        exposed as self.mean and self.std for inspection and serialization.

    Args:
        root: path to the preprocessed SKAB folder on Drive.
        window_size: timesteps per window.
        stride: step between consecutive windows.
            Default: window_size (non-overlapping).
            Smaller = more samples via overlap (useful for training).
        normal_only: if True, yields only windows with zero anomalous timesteps.
        subsets: optional whitelist of top-level SKAB subfolders
            (e.g. ["anomaly-free", "valve1"]). None = all.
        transform: optional callable applied to each window before return.
        normalize: if True (default), apply per-channel standardization
            using stats from the anomaly-free subset.
    """

    def __init__(
        self,
        root,
        window_size: int = 256,
        stride: Optional[int] = None,
        normal_only: bool = False,
        subsets: Optional[Sequence[str]] = None,
        transform: Optional[Callable] = None,
        normalize: bool = True,
    ):
        self.root = Path(root)
        self.window_size = window_size
        self.stride = stride if stride is not None else window_size
        self.transform = transform
        self.normalize = normalize

        if not self.root.exists():
            raise FileNotFoundError(f"SKAB root not found: {self.root}")

        all_paths = sorted(self.root.rglob("*.pt"))

        if not all_paths:
            raise FileNotFoundError(f"No .pt files found under {self.root}")

        # Filter by subset.
        file_paths = []
        for p in all_paths:
            subset = p.relative_to(self.root).parts[0]
            if subsets is not None and subset not in subsets:
                continue
            file_paths.append(p)

        # Preload every file (SKAB is small — ~35 files, tens of MB).
        # Keeps __getitem__ to a slice op, no disk I/O.
        self.files = []
        for p in file_paths:
            sample = torch.load(p, weights_only=True)
            self.files.append({
                "data": sample["data"],
                "anomaly": sample.get("anomaly"),  # may be None for anomaly-free
                "path": p,
            })

        # Fit normalization stats on the anomaly-free subset.
        # Done BEFORE window index construction so labels / stats are consistent
        # even if the caller passes subsets=[...] that excludes anomaly-free
        # at eval time (stats still come from the known-good baseline).
        if self.normalize:
            self.mean, self.std = self._compute_norm_stats()
        else:
            self.mean = None
            self.std = None

        # Build the window index: (file_idx, window_start, window_label).
        # Pre-computing labels lets us filter normal_only upfront.
        self.windows = []
        for fi, f in enumerate(self.files):
            data = f["data"]
            anomaly = f["anomaly"]
            n_timesteps = data.shape[1]

            if n_timesteps < self.window_size:
                continue  # file too short to make even one window

            for start in range(0, n_timesteps - self.window_size + 1, self.stride):
                if anomaly is None:
                    label = 0
                else:
                    label = int(anomaly[start:start + self.window_size].max())

                if normal_only and label != 0:
                    continue

                self.windows.append((fi, start, label))

        if not self.windows:
            raise RuntimeError(
                "No SKAB windows match the given filters "
                f"(window_size={self.window_size}, stride={self.stride}, "
                f"normal_only={normal_only}, subsets={subsets})"
            )

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def _compute_norm_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute per-channel (mean, std) over ALL timesteps in the
        'anomaly-free' subset. Returns (n_channels,)-shaped tensors.

        Why anomaly-free only:
          - All timesteps are guaranteed normal (unambiguous).
          - Mirrors how a deployed system would fit normalization: on a
            known-good baseline recording, then applied forever.
          - No train/eval leakage: stats never see abnormal windows or
            the valve1/valve2/other subsets that drive evaluation.
        """
        # Scan the already-loaded files (not disk) — reuses what's in RAM.
        anomaly_free_chunks = []
        for f in self.files:
            # Subset = first path component relative to root
            subset = f["path"].relative_to(self.root).parts[0]
            if subset == "anomaly-free":
                anomaly_free_chunks.append(f["data"])

        if not anomaly_free_chunks:
            raise RuntimeError(
                "normalize=True but no 'anomaly-free' subset found under "
                f"{self.root}. Options: pass subsets=['anomaly-free', ...] "
                "to include it, or pass normalize=False to skip normalization."
            )

        # Concatenate along time axis: (n_channels, total_timesteps)
        combined = torch.cat(anomaly_free_chunks, dim=1)

        mean = combined.mean(dim=1)
        std = combined.std(dim=1)

        # Guard against degenerate channels (constant signal → std = 0).
        # Replacing std<eps with 1.0 keeps division safe; such channels
        # effectively become (x - mean) with unit scale.
        eps = 1e-6
        std = torch.where(std < eps, torch.ones_like(std), std)

        return mean, std

    def get_norm_stats(self) -> Optional[dict]:
        """Return the fitted normalization stats (or None if disabled)."""
        if not self.normalize:
            return None
        return {
            "mean": self.mean.clone(),
            "std": self.std.clone(),
        }

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        fi, start, label = self.windows[idx]
        f = self.files[fi]
        data = f["data"][:, start:start + self.window_size]

        if self.normalize:
            # Broadcast (n_channels,) stats across the time axis.
            data = (data - self.mean.unsqueeze(1)) / self.std.unsqueeze(1)

        if self.transform is not None:
            data = self.transform(data)

        return {
            "data": data,
            "label": label,
            "subset": f["path"].relative_to(self.root).parts[0],
            "path": str(f["path"]),
            "window_start": start,
        }


# -------------------------------------------------------------------
# Smoke test — run this cell in Colab after mounting Drive to verify
# -------------------------------------------------------------------

if __name__ == "__main__":
    # Example paths — adjust to wherever you mounted Drive.
    MIMII_ROOT = "/content/drive/MyDrive/qlr-1d-anomaly/preprocessed/mimii"
    SKAB_ROOT = "/content/drive/MyDrive/qlr-1d-anomaly/preprocessed/skab"

    print("=" * 60)
    print("MIMII")
    print("=" * 60)
    ds = MIMIIDataset(MIMII_ROOT, normal_only=True)
    print(f"  normal clips: {len(ds)}")
    sample = ds[0]
    print(f"  sample data shape:   {tuple(sample['data'].shape)}")
    print(f"  sample label:        {sample['label']}")
    print(f"  sample machine_type: {sample['machine_type']}")
    print(f"  sample machine_id:   {sample['machine_id']}")

    print()
    ds_all = MIMIIDataset(MIMII_ROOT, normal_only=False)
    n_normal = sum(1 for p in ds_all.paths if "normal" in p.parts)
    n_abnormal = len(ds_all) - n_normal
    print(f"  all clips: {len(ds_all)} (normal={n_normal}, abnormal={n_abnormal})")

    print()
    print("=" * 60)
    print("SKAB (normalized)")
    print("=" * 60)
    ds = SKABDataset(SKAB_ROOT, window_size=256, normal_only=True, normalize=True)
    print(f"  normal windows: {len(ds)}")
    print(f"  per-channel mean (fitted on anomaly-free):")
    for i, m in enumerate(ds.mean.tolist()):
        print(f"    ch{i}: mean={m:9.3f}  std={ds.std[i].item():9.3f}")
    sample = ds[0]
    print(f"  sample data shape:    {tuple(sample['data'].shape)}")
    print(f"  sample data range:    [{sample['data'].min():.3f}, {sample['data'].max():.3f}]")
    print(f"  sample data mean/std: {sample['data'].mean():.3f}, {sample['data'].std():.3f}")
    print(f"  sample label:         {sample['label']}")
    print(f"  sample subset:        {sample['subset']}")

    print()
    ds_all = SKABDataset(SKAB_ROOT, window_size=256, normal_only=False, normalize=True)
    n_normal = sum(1 for (_, _, lbl) in ds_all.windows if lbl == 0)
    n_abnormal = len(ds_all) - n_normal
    print(f"  all windows: {len(ds_all)} (normal={n_normal}, abnormal={n_abnormal})")

    print()
    print("Sanity check: disabling normalize=False should recover original SKAB scale")
    ds_unnorm = SKABDataset(SKAB_ROOT, window_size=256, normal_only=True, normalize=False)
    sample_unnorm = ds_unnorm[0]
    print(f"  unnormalized sample range: [{sample_unnorm['data'].min():.3f}, {sample_unnorm['data'].max():.3f}]")