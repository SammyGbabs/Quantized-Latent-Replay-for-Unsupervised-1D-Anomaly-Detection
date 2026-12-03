# models/replay_buffer.py
"""
Quantized Latent Replay Buffer for continual unsupervised anomaly detection.

Three write policies, all design-choices justified:
  - "fifo"       — ring buffer; oldest evicted when full.
                   Matches Ravaglia et al. 2021 (QLR on PULP). [cited]
  - "reservoir"  — Vitter's reservoir sampling; uniform probability across
                   the whole stream.
                   Rolnick et al. 2019 "Experience Replay for Continual
                   Learning"; Chaudhry et al. 2019 "On Tiny Episodic
                   Memories in Continual Learning". [cited]
  - "two_tier"   — a fraction of capacity used as a short FIFO front-end,
                   remainder as a reservoir back-end. New latents enter the
                   FIFO tier; items evicted from the FIFO tier roll the
                   reservoir die for the long-term tier.
                   No canonical citation — we propose and evaluate. [rationale]

Per-tensor asymmetric quantization at 2, 4, or 8 bits, with REAL bit-packing
(4 values/byte at 2-bit, 2 values/byte at 4-bit). Memory accounting is honest:
`memory_bytes` reflects the on-chip footprint the MCU would actually see.

Normalcy gate (optional, default on):
  In supervised continual learning, buffer contents are always valid class
  examples. In our unsupervised setting, there is no label at inference time,
  so a faulty signal CAN enter the buffer by accident and be replayed as if
  it were normal — corrupting the decoder.
  We prevent this with a rolling reconstruction-error gate: reject any latent
  whose reconstruction error exceeds the `gate_percentile` of the most recent
  `gate_window` errors. During warmup (first `gate_warmup` adds) the gate is
  disabled so the buffer and the percentile estimate can both initialize.
  This is novel to our setting — no supervised CL method needs it. [rationale]

Shape contract:
  - latent_shape: shape of a single encoder output, e.g. (16, 79) for MIMII,
    (16, 64) for SKAB at window_size=256.
  - add(latent, error):      latent is (*latent_shape,) float tensor
  - add_batch(latents, errs): latents is (B, *latent_shape) float tensor
  - sample(n) -> (n, *latent_shape) float32 tensor on the configured device.
"""

from collections import deque
from typing import Optional, Tuple

import math
import numpy as np
import torch


# -------------------------------------------------------------------
# Bit-packing helpers (real packing, not lazy)
# -------------------------------------------------------------------

def _pack_bits(values: np.ndarray, bit_width: int) -> np.ndarray:
    """
    Pack a 1D uint8 array (each value in [0, 2^bit_width - 1]) into tightly-
    packed bytes. MSB-first within each byte.

    bit_width=8 → 1 value/byte (no packing)
    bit_width=4 → 2 values/byte
    bit_width=2 → 4 values/byte
    """
    if bit_width == 8:
        return values.astype(np.uint8)

    assert bit_width in (2, 4), f"bit_width must be 2, 4, or 8 (got {bit_width})"

    per_byte = 8 // bit_width
    n = len(values)
    pad = (-n) % per_byte
    if pad:
        values = np.concatenate([values, np.zeros(pad, dtype=np.uint8)])

    reshaped = values.reshape(-1, per_byte).astype(np.uint16)
    shifts = np.array(
        [bit_width * (per_byte - 1 - i) for i in range(per_byte)],
        dtype=np.uint16,
    )
    packed = np.sum(reshaped << shifts, axis=1).astype(np.uint8)
    return packed


def _unpack_bits(packed: np.ndarray, bit_width: int, n_values: int) -> np.ndarray:
    """Invert _pack_bits. Returns a 1D uint8 array of length n_values."""
    if bit_width == 8:
        return packed[:n_values].copy()

    assert bit_width in (2, 4)

    per_byte = 8 // bit_width
    mask = (1 << bit_width) - 1
    shifts = np.array(
        [bit_width * (per_byte - 1 - i) for i in range(per_byte)],
        dtype=np.uint16,
    )

    expanded = (packed[:, np.newaxis].astype(np.uint16) >> shifts) & mask
    return expanded.flatten()[:n_values].astype(np.uint8)


# -------------------------------------------------------------------
# Quantization helpers (per-tensor asymmetric)
# -------------------------------------------------------------------
# Asymmetric, per-tensor: one (scale, min_val) pair per stored sample.
# Scale = (max - min) / (2^bit_width - 1); quantized = round((x - min)/scale).
# Dequantized = q * scale + min.
#
# Rationale for per-tensor (not per-channel):
#   The latent is already low-dimensional (e.g., 16 channels). Per-channel
#   quantization would add 16× the metadata (16 scales + 16 mins per sample)
#   — at capacity=500 and 4-bit, that overhead can exceed the payload savings.
#   Per-tensor is the right trade-off here. [rationale]
# -------------------------------------------------------------------

def _quantize_tensor(
    x: torch.Tensor,
    bit_width: int,
) -> Tuple[np.ndarray, float, float]:
    """
    Quantize a single latent tensor to bit_width bits, per-tensor asymmetric.
    Returns (packed_bytes, scale, min_val).
    """
    x_flat = x.detach().cpu().float().view(-1).numpy()

    x_min = float(x_flat.min())
    x_max = float(x_flat.max())

    levels = (1 << bit_width) - 1  # 3, 15, or 255

    # Degenerate case: all values identical — scale=0 would blow up.
    if x_max == x_min:
        q = np.zeros_like(x_flat, dtype=np.uint8)
        packed = _pack_bits(q, bit_width)
        return packed, 0.0, x_min

    scale = (x_max - x_min) / levels
    q = np.round((x_flat - x_min) / scale).astype(np.int32)
    q = np.clip(q, 0, levels).astype(np.uint8)

    packed = _pack_bits(q, bit_width)
    return packed, scale, x_min


def _dequantize_tensor(
    packed: np.ndarray,
    scale: float,
    min_val: float,
    bit_width: int,
    latent_shape: Tuple[int, ...],
) -> torch.Tensor:
    """Invert _quantize_tensor. Returns a float32 torch tensor of latent_shape."""
    n_values = int(np.prod(latent_shape))
    q = _unpack_bits(packed, bit_width, n_values).astype(np.float32)
    x = q * scale + min_val
    return torch.from_numpy(x).view(latent_shape)


# -------------------------------------------------------------------
# Main buffer class
# -------------------------------------------------------------------

class QuantizedReplayBuffer:
    """
    A quantized latent replay buffer with pluggable write policy and an
    optional normalcy gate. Storage is kept on CPU as packed uint8 bytes;
    sampled latents are moved to `device` for consumption.
    """

    VALID_POLICIES = ("fifo", "reservoir", "two_tier")

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        capacity: int = 500,
        bit_width: int = 8,
        policy: str = "two_tier",
        recent_fraction: float = 0.2,
        use_normalcy_gate: bool = True,
        gate_percentile: float = 95.0,
        gate_window: int = 1000,
        gate_warmup: int = 50,
        device: str = "cpu",
        seed: int = 0,
    ):
        # ---- Validate ----
        if policy not in self.VALID_POLICIES:
            raise ValueError(
                f"policy must be one of {self.VALID_POLICIES}; got {policy!r}"
            )
        if bit_width not in (2, 4, 8):
            raise ValueError(f"bit_width must be 2, 4, or 8; got {bit_width}")
        if not 0.0 <= recent_fraction <= 1.0:
            raise ValueError(f"recent_fraction must be in [0, 1]; got {recent_fraction}")
        if not 0.0 < gate_percentile < 100.0:
            raise ValueError(
                f"gate_percentile must be in (0, 100); got {gate_percentile}"
            )

        self.latent_shape = tuple(latent_shape)
        self.capacity = capacity
        self.bit_width = bit_width
        self.policy = policy
        self.recent_fraction = recent_fraction
        self.use_normalcy_gate = use_normalcy_gate
        self.gate_percentile = gate_percentile
        self.gate_window = gate_window
        self.gate_warmup = gate_warmup
        self.device = device

        # ---- Storage ----
        self._n_values = int(np.prod(self.latent_shape))
        # Packed bytes per sample at the chosen bit_width (ceiling division)
        self._packed_bytes_per_sample = math.ceil(self._n_values * bit_width / 8)

        # uint8 packed payload + float32 (scale, min) per sample
        self._packed = np.zeros(
            (capacity, self._packed_bytes_per_sample), dtype=np.uint8
        )
        self._scales = np.zeros(capacity, dtype=np.float32)
        self._mins = np.zeros(capacity, dtype=np.float32)
        self._valid = np.zeros(capacity, dtype=bool)

        # ---- Policy state ----
        # FIFO: head pointer for the next write.
        # Two-tier: slots [0 : recent_capacity] form the FIFO tier;
        #           slots [recent_capacity : capacity] form the reservoir tier.
        if policy == "two_tier":
            self._recent_capacity = max(1, int(round(capacity * recent_fraction)))
            self._longterm_capacity = capacity - self._recent_capacity
        else:
            self._recent_capacity = capacity
            self._longterm_capacity = 0

        self._fifo_head = 0                 # Next FIFO slot to write
        self._seen_in_fifo = 0              # Items ever added to FIFO tier
        self._seen_in_longterm = 0          # Items that attempted the longterm tier
        self._total_adds = 0                # Items attempted (incl. gate rejects)
        self._accepted = 0                  # Items that passed the gate

        # ---- Normalcy gate state ----
        # Rolling window of recent reconstruction errors for percentile estimation.
        # Bounded deque is O(1) append; percentile on it is O(n) but n ≤ gate_window.
        self._error_window: deque = deque(maxlen=gate_window)

        # ---- RNG ----
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return int(self._valid.sum())

    @property
    def memory_bytes(self) -> int:
        """
        Honest on-chip memory footprint IF the buffer were deployed with real
        bit-packing. Counts:
          - packed payload bytes (capacity × packed_bytes_per_sample)
          - per-sample scale and min (capacity × 8 bytes)
          - a validity bitmap (ceil(capacity / 8) bytes)
        Does NOT count Python/numpy object overhead on the host — that's
        development-time cost, not deployment cost.
        """
        payload = self.capacity * self._packed_bytes_per_sample
        metadata = self.capacity * 8               # float32 scale + float32 min
        validity = math.ceil(self.capacity / 8)    # 1 bit per slot
        return payload + metadata + validity

    @property
    def memory_breakdown(self) -> dict:
        """Memory footprint broken down by component. Useful for the paper table."""
        return {
            "packed_payload_bytes": self.capacity * self._packed_bytes_per_sample,
            "per_sample_metadata_bytes": self.capacity * 8,
            "validity_bitmap_bytes": math.ceil(self.capacity / 8),
            "total_bytes": self.memory_bytes,
            "bytes_per_sample_amortized": self.memory_bytes / self.capacity,
        }

    def stats(self) -> dict:
        """Operational stats for logging / debugging."""
        return {
            "capacity": self.capacity,
            "filled": len(self),
            "total_adds": self._total_adds,
            "accepted": self._accepted,
            "gate_reject_rate": 1 - self._accepted / max(self._total_adds, 1),
            "policy": self.policy,
            "bit_width": self.bit_width,
            "gate_on": self.use_normalcy_gate,
            "memory_bytes": self.memory_bytes,
        }

    def add(
        self,
        latent: torch.Tensor,
        reconstruction_error: Optional[float] = None,
    ) -> bool:
        """
        Add a single latent to the buffer. Returns True if stored, False if
        rejected (gate reject, or reservoir probability).
        """
        self._total_adds += 1

        # ---- Normalcy gate ----
        if (
            self.use_normalcy_gate
            and reconstruction_error is not None
            and self._total_adds > self.gate_warmup
            and len(self._error_window) >= max(10, self.gate_warmup // 2)
        ):
            threshold = float(np.percentile(self._error_window, self.gate_percentile))
            if reconstruction_error > threshold:
                # Record the error even on reject — gate adapts over time.
                self._error_window.append(reconstruction_error)
                return False

        if reconstruction_error is not None:
            self._error_window.append(reconstruction_error)

        # ---- Policy-specific write ----
        stored = self._write_by_policy(latent)
        if stored:
            self._accepted += 1
        return stored

    def add_batch(
        self,
        latents: torch.Tensor,
        reconstruction_errors: Optional[torch.Tensor] = None,
    ) -> int:
        """
        Add a batch of latents. Returns the number actually stored.
        latents: (B, *latent_shape)
        reconstruction_errors: (B,) or None
        """
        n_stored = 0
        for i in range(latents.shape[0]):
            err = (
                float(reconstruction_errors[i])
                if reconstruction_errors is not None
                else None
            )
            if self.add(latents[i], err):
                n_stored += 1
        return n_stored

    def sample(self, n: int, with_replacement: bool = False) -> torch.Tensor:
        """
        Sample n latents, dequantized, on self.device.
        Returns: (n, *latent_shape) float32 tensor.
        Raises RuntimeError if buffer is empty.
        """
        valid_indices = np.flatnonzero(self._valid)
        if len(valid_indices) == 0:
            raise RuntimeError("Replay buffer is empty; cannot sample.")

        # Two-tier: sample proportionally from each tier for honest coverage.
        if self.policy == "two_tier":
            return self._sample_two_tier(n, valid_indices, with_replacement)

        if with_replacement or n > len(valid_indices):
            chosen = self._rng.choice(valid_indices, size=n, replace=True)
        else:
            chosen = self._rng.choice(valid_indices, size=n, replace=False)

        tensors = [self._load_slot(int(s)) for s in chosen]
        return torch.stack(tensors).to(self.device)

    # ------------------------------------------------------------------
    # Policy-specific write logic
    # ------------------------------------------------------------------

    def _write_by_policy(self, latent: torch.Tensor) -> bool:
        if self.policy == "fifo":
            slot = self._fifo_head
            self._fifo_head = (self._fifo_head + 1) % self.capacity
            self._seen_in_fifo += 1
            self._store_at(slot, latent)
            return True

        if self.policy == "reservoir":
            return self._reservoir_write(latent, slot_start=0, slot_end=self.capacity)

        if self.policy == "two_tier":
            return self._two_tier_write(latent)

        raise ValueError(f"Unreachable: unknown policy {self.policy}")

    def _reservoir_write(
        self,
        latent: torch.Tensor,
        slot_start: int,
        slot_end: int,
    ) -> bool:
        """
        Classic Vitter reservoir sampling over slots [slot_start, slot_end).
        Returns True if stored, False if the die-roll rejected the item.
        """
        tier_capacity = slot_end - slot_start
        # How many items have been offered to this tier so far (including this one).
        self._seen_in_longterm += 1
        offered = self._seen_in_longterm

        # First `tier_capacity` items fill the tier.
        if offered <= tier_capacity:
            slot = slot_start + (offered - 1)
            self._store_at(slot, latent)
            return True

        # Thereafter, replace with probability tier_capacity / offered.
        if self._rng.random() < tier_capacity / offered:
            slot = slot_start + self._rng.integers(0, tier_capacity)
            self._store_at(int(slot), latent)
            return True

        return False

    def _two_tier_write(self, latent: torch.Tensor) -> bool:
        """
        Write to the FIFO tier. The item evicted from the FIFO tier (the oldest
        occupant of the slot we're about to overwrite) is offered to the
        reservoir tier via Vitter's rule — so the long-term tier eventually
        sees a representative sample of everything that passed through FIFO.
        """
        slot = self._fifo_head  # 0 ≤ slot < _recent_capacity

        # Capture the evicted item (if any) BEFORE overwriting it.
        evicted_latent: Optional[torch.Tensor] = None
        if self._valid[slot]:
            evicted_latent = self._load_slot(slot)

        # Overwrite FIFO slot with the new item.
        self._store_at(slot, latent)
        self._fifo_head = (self._fifo_head + 1) % self._recent_capacity
        self._seen_in_fifo += 1

        # Offer the evicted latent to the reservoir tier.
        if evicted_latent is not None and self._longterm_capacity > 0:
            self._reservoir_write(
                evicted_latent,
                slot_start=self._recent_capacity,
                slot_end=self.capacity,
            )

        return True

    def _sample_two_tier(
        self,
        n: int,
        valid_indices: np.ndarray,
        with_replacement: bool,
    ) -> torch.Tensor:
        """
        Sample proportionally from each tier (by filled capacity, not nominal).
        This avoids the long-term tier being under-represented early on when it
        is still being built up.
        """
        recent_mask = valid_indices < self._recent_capacity
        recent_valid = valid_indices[recent_mask]
        longterm_valid = valid_indices[~recent_mask]

        n_recent_filled = len(recent_valid)
        n_longterm_filled = len(longterm_valid)
        total_filled = n_recent_filled + n_longterm_filled

        if total_filled == 0:
            raise RuntimeError("Both tiers empty; cannot sample.")

        # Proportional split
        n_recent = min(
            n_recent_filled,
            round(n * n_recent_filled / total_filled),
        )
        n_longterm = n - n_recent

        # Clamp if long-term is short
        if n_longterm > n_longterm_filled and not with_replacement:
            n_longterm = n_longterm_filled
            n_recent = n - n_longterm

        parts = []
        if n_recent > 0:
            chosen = self._rng.choice(
                recent_valid, size=n_recent, replace=with_replacement
            )
            parts.extend(self._load_slot(int(s)) for s in chosen)
        if n_longterm > 0:
            chosen = self._rng.choice(
                longterm_valid,
                size=n_longterm,
                replace=(with_replacement or n_longterm > n_longterm_filled),
            )
            parts.extend(self._load_slot(int(s)) for s in chosen)

        return torch.stack(parts).to(self.device)

    # ------------------------------------------------------------------
    # Storage primitives
    # ------------------------------------------------------------------

    def _store_at(self, slot: int, latent: torch.Tensor) -> None:
        if tuple(latent.shape) != self.latent_shape:
            raise ValueError(
                f"latent shape {tuple(latent.shape)} does not match configured "
                f"{self.latent_shape}"
            )
        packed, scale, min_val = _quantize_tensor(latent, self.bit_width)
        self._packed[slot, : len(packed)] = packed
        self._scales[slot] = scale
        self._mins[slot] = min_val
        self._valid[slot] = True

    def _load_slot(self, slot: int) -> torch.Tensor:
        return _dequantize_tensor(
            packed=self._packed[slot],
            scale=float(self._scales[slot]),
            min_val=float(self._mins[slot]),
            bit_width=self.bit_width,
            latent_shape=self.latent_shape,
        )

    # ------------------------------------------------------------------
    # Serialization — checkpoint and resume
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        """
        Return a complete snapshot of buffer state for checkpointing.
        Includes the config so load_state_dict can validate compatibility.
        """
        return {
            "config": {
                "latent_shape": tuple(self.latent_shape),
                "capacity": int(self.capacity),
                "bit_width": int(self.bit_width),
                "policy": str(self.policy),
                "recent_fraction": float(self.recent_fraction),
                "use_normalcy_gate": bool(self.use_normalcy_gate),
                "gate_percentile": float(self.gate_percentile),
                "gate_window": int(self.gate_window),
                "gate_warmup": int(self.gate_warmup),
            },
            # Numpy arrays — copied to detach from internal state
            "packed": self._packed.copy(),
            "scales": self._scales.copy(),
            "mins": self._mins.copy(),
            "valid": self._valid.copy(),
            # Policy state
            "fifo_head": int(self._fifo_head),
            "recent_capacity": int(self._recent_capacity),
            "longterm_capacity": int(self._longterm_capacity),
            "seen_in_fifo": int(self._seen_in_fifo),
            "seen_in_longterm": int(self._seen_in_longterm),
            "total_adds": int(self._total_adds),
            "accepted": int(self._accepted),
            # Gate state
            "error_window": list(self._error_window),
            # RNG state — preserves exact reproducibility across resume
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        """
        Restore state from a state_dict produced by state_dict().

        If strict=True (default), validates that the saved config matches
        the current buffer's config — prevents accidentally loading a
        checkpoint from a different experimental configuration.
        """
        if strict:
            for k, expected in state["config"].items():
                actual = getattr(self, k)
                if k == "latent_shape":
                    actual = tuple(actual)
                    expected = tuple(expected)
                if actual != expected:
                    raise ValueError(
                        f"Buffer config mismatch on reload: "
                        f"saved {k}={expected!r}, current {k}={actual!r}. "
                        f"Pass strict=False to override (risky)."
                    )

        self._packed = np.asarray(state["packed"], dtype=np.uint8).copy()
        self._scales = np.asarray(state["scales"], dtype=np.float32).copy()
        self._mins = np.asarray(state["mins"], dtype=np.float32).copy()
        self._valid = np.asarray(state["valid"], dtype=bool).copy()
        self._fifo_head = int(state["fifo_head"])
        self._recent_capacity = int(state["recent_capacity"])
        self._longterm_capacity = int(state["longterm_capacity"])
        self._seen_in_fifo = int(state["seen_in_fifo"])
        self._seen_in_longterm = int(state["seen_in_longterm"])
        self._total_adds = int(state["total_adds"])
        self._accepted = int(state["accepted"])
        self._error_window = deque(state["error_window"], maxlen=self.gate_window)
        self._rng.bit_generator.state = state["rng_state"]


# -------------------------------------------------------------------
# Quick sanity check — run this file directly
# -------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)

    latent_shape = (16, 79)  # MIMII-sized latent
    n_values = int(np.prod(latent_shape))

    print("=" * 70)
    print("QuantizedReplayBuffer sanity check")
    print("=" * 70)

    for bit_width in (2, 4, 8):
        print(f"\n--- bit_width={bit_width} ---")
        buf = QuantizedReplayBuffer(
            latent_shape=latent_shape,
            capacity=100,
            bit_width=bit_width,
            policy="two_tier",
            recent_fraction=0.2,
            use_normalcy_gate=True,
            gate_warmup=10,
        )

        # Push 500 synthetic latents with a mix of normal and anomalous errors.
        # Anomalous errors drawn from a higher-mean distribution so they get gated.
        n_anomalies_offered = 0
        for i in range(500):
            latent = torch.randn(*latent_shape)
            if i % 20 == 0:  # 5% "anomalies"
                err = float(np.random.exponential(20.0))
                n_anomalies_offered += 1
            else:
                err = float(np.random.exponential(1.0))
            buf.add(latent, reconstruction_error=err)

        samples = buf.sample(32)

        s = buf.stats()
        mb = buf.memory_breakdown
        print(f"  filled:         {len(buf)} / {buf.capacity}")
        print(f"  total adds:     {s['total_adds']}  accepted: {s['accepted']}")
        print(f"  gate reject %:  {100 * s['gate_reject_rate']:.1f}%")
        print(f"  anomalies offered: {n_anomalies_offered}")
        print(f"  sampled shape:  {tuple(samples.shape)}")
        print(f"  memory total:   {mb['total_bytes']:,} bytes "
              f"(≈ {mb['total_bytes']/1024:.1f} KB)")
        print(f"    payload:      {mb['packed_payload_bytes']:,} bytes")
        print(f"    metadata:     {mb['per_sample_metadata_bytes']:,} bytes")
        print(f"    bytes/sample: {mb['bytes_per_sample_amortized']:.1f}")

    # ---- state_dict / load_state_dict round-trip test ----
    print("\n--- checkpoint round-trip test (state_dict → load_state_dict) ---")
    buf_a = QuantizedReplayBuffer(
        latent_shape=latent_shape, capacity=50, bit_width=4,
        policy="two_tier", use_normalcy_gate=True, seed=7,
    )
    # Push some real data + errors through
    for i in range(80):
        z = torch.randn(*latent_shape)
        e = float(np.random.exponential(1.0)) if i % 15 else float(np.random.exponential(20.0))
        buf_a.add(z, reconstruction_error=e)

    # Snapshot state and construct a fresh buffer of identical config
    saved = buf_a.state_dict()
    buf_b = QuantizedReplayBuffer(
        latent_shape=latent_shape, capacity=50, bit_width=4,
        policy="two_tier", use_normalcy_gate=True, seed=99,  # different seed
    )
    buf_b.load_state_dict(saved)

    # Compare: sampling from both should give identical latents (deterministic after load)
    samples_a = buf_a.sample(16).numpy()
    samples_b = buf_b.sample(16).numpy()
    samples_match = np.allclose(samples_a, samples_b)
    stats_match = buf_a.stats() == buf_b.stats()
    print(f"  samples identical after load: {samples_match}  (expected: True)")
    print(f"  stats identical after load:   {stats_match}  (expected: True)")

    # Reject on config mismatch
    buf_wrong = QuantizedReplayBuffer(
        latent_shape=latent_shape, capacity=50, bit_width=8,  # wrong bit_width
        policy="two_tier", use_normalcy_gate=True, seed=7,
    )
    try:
        buf_wrong.load_state_dict(saved, strict=True)
        print("  strict mismatch detection: FAILED (no error raised)")
    except ValueError as e:
        print(f"  strict mismatch detection: OK ({str(e).split('.')[0][:60]}...)")

    # Round-trip accuracy check: compare reconstructed vs original.
    print("\n--- round-trip accuracy at 4-bit ---")
    buf = QuantizedReplayBuffer(
        latent_shape=latent_shape, capacity=10, bit_width=4,
        policy="fifo", use_normalcy_gate=False,
    )
    original = torch.randn(*latent_shape) * 2.0 + 0.5
    buf.add(original)
    recovered = buf.sample(1)[0]
    rmse = ((original - recovered) ** 2).mean().sqrt().item()
    val_range = float(original.max() - original.min())
    print(f"  original range: {val_range:.3f}")
    print(f"  RMSE after 4-bit round-trip: {rmse:.4f}")
    print(f"  expected RMSE scale (range / (2^4 * sqrt(12))): "
          f"{val_range / (15 * 12**0.5):.4f}")