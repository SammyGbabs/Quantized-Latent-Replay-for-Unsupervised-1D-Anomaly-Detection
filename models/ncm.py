# models/ncm.py
"""
NCM-style drift discriminator for the QLR-1D project.

Role in the system
------------------
The NCMDiscriminator sits downstream of the autoencoder's `encode_for_ncm()`
method (L2-normalized mean-pooled latents of shape (16,)) and does three
jobs at once:

  1. SCORE   each new latent against existing cluster centroids (anomaly
             signaling and as the second half of the buffer's AND gate).
  2. DETECT  drift by watching for sustained coherent novelty (not isolated
             outliers).
  3. SPAWN   new clusters when drift is confirmed; this triggers a replay-
             based adaptation step in the training loop.

Design, in one page
-------------------

Latent representation
    L2-normalized mean-pooled encoder output, (16,). Distance between
    two latents on the unit sphere is Euclidean (equivalent up to monotonic
    transform to cosine distance). See FaceNet (Schroff et al. 2015) §3.2.

Cluster representation
    Each cluster is (centroid, radius, member_count, last_updated_tick).
    Radius is the running p95 of distances from members to centroid.
    Per-cluster (not global) because different clusters have different
    natural spread. Covariance / Mahalanobis rejected as too heavy for TinyML.

Initial cluster set — cold-start (k=1) as primary
    The primary deployment convention is a SINGLE cluster at the centroid
    of the pretraining latents, with initial_radius = p95 of training-point
    distances from that centroid. New clusters emerge via the spawn rule.
    This matches the streaming-clustering subfield convention (DenStream,
    Cao et al. 2006; DP-Means, Kulis & Jordan 2012; AutoCloud; INCAD) where
    k is an output of the data, not a predefined hyperparameter.

    Two ablation-only alternatives exist (`fit_from_latents` with fixed k,
    `fit_with_silhouette` for selected k). These are NOT the primary method;
    they exist only to produce the sensitivity table in the paper's appendix
    showing results are insensitive to the initialization choice.

Spawn rule — double-gated with CUSUM-style leaky pending counter
    On each observation z, compute d = distance to nearest cluster centroid.
      IF d <= novelty_threshold * nearest.radius:
          assign z to nearest cluster, decay pending counter by w_normal.
      ELSE (novel):
          add z to pending queue, increment pending counter by w_novel.
          IF pending_counter >= min_count
             AND max_pairwise_distance(pending) <= consistency_window:
              spawn new cluster at centroid of pending; trigger adaptation.
          IF pending queue exceeds max_pending but coherence failed:
              pop oldest (treats as scattered outliers, keep looking).

    Double gate separates isolated anomalies (filled pending but coherence
    fails) from genuine drift (filled pending AND coherent). CUSUM-style
    leaky decay (vs hard reset on any normal observation) prevents a single
    stray normal reading from wiping out 19 novel observations of coherent
    drift. Framed as a coherent-pending extension of DP-Means with CUSUM
    change detection — cites Page 1954, Lorden 1971, Kulis & Jordan 2012.

Cluster cap
    max_clusters=10 with LRU eviction on spawn. Prevents unbounded growth
    on MCU; same spirit as FIFO on clusters.

Memory
    10 clusters × (16-dim centroid + ~4 scalars) × 4 bytes ≈ 760 bytes.
    Plus 20-slot pending buffer × 16 × 4 ≈ 1280 bytes. Total ≈ 2 KB.
    Trivial against the 256 KB SRAM ceiling.

Behavioral property worth noting (for the paper)
------------------------------------------------
After a period of scattered outliers (incoherent novel observations), the
pending queue fills with non-coherent entries. The algorithm correctly
refuses to spawn until that incoherent state clears — either through
normal observations decaying the counter, or through the deque's maxlen
rolling the old entries out. This is the intended behavior: an isolated
burst of weird readings is not drift, and the algorithm waits for genuine
sustained coherent novelty before committing to a new cluster. The
practical implication is that NCM has a bounded "memory" of recent weirdness
and takes a bounded number of observations (max_pending + min_count) to
recover after a chaotic period.
"""

from collections import deque
from typing import Callable, Optional, Sequence

import math
import numpy as np


# -------------------------------------------------------------------
# Main class
# -------------------------------------------------------------------

class NCMDiscriminator:
    """
    Nearest-Class-Mean-style drift discriminator for unsupervised 1D AD.

    Operates on L2-normalized mean-pooled latents produced by
    `Conv1DAutoencoder.encode_for_ncm()`.

    Construct via one of three classmethods:
      - `cold_start`        PRIMARY. Single-cluster init. Streaming-clustering
                            convention (DenStream / DP-Means / AutoCloud / INCAD).
      - `fit_from_latents`  Ablation-only. Fixed-k k-means warm start.
      - `fit_with_silhouette` Ablation-only. Silhouette-selected-k warm start.

    Call `observe(latent)` on each new observation; it returns a decision dict
    including whether a new cluster was spawned (the drift trigger).
    """

    DEFAULTS = dict(
        novelty_threshold=2.0,       # "novel" if d > this × nearest.radius
        min_count=20,                 # spawn threshold on pending counter
        consistency_window=3.0,       # MULTIPLIER (not absolute) on reference
                                      # cluster's radius; pending is coherent if
                                      # max pairwise distance ≤ this × radius_0.
                                      # Updated 2026-12-03 from absolute 1.5 to
                                      # radius-relative 3.0 so coherence scales
                                      # to any signal (recon_error as well as
                                      # unit-sphere latents). See log §3.
        w_novel=1.0,                  # pending counter increment on novel obs
        w_normal=1.0,                 # pending counter decay on normal obs
        max_pending=50,               # pending queue cap (ages out oldest)
        max_clusters=10,              # LRU-evicted on new spawn
        radius_percentile=95.0,       # per-cluster radius = this percentile
        min_radius=1e-3,              # floor on radius to avoid degenerate clusters
        l2_normalize=True,            # True → unit-sphere latents (default,
                                      # matches encode_for_ncm output).
                                      # False → raw-scale signal (e.g. scalar
                                      # recon_error, where magnitude matters
                                      # and must not be collapsed to 1.0).
    )

    def __init__(
        self,
        latent_dim: int,
        initial_centroid: np.ndarray,
        initial_radius: float,
        novelty_threshold: float = DEFAULTS["novelty_threshold"],
        min_count: float = DEFAULTS["min_count"],
        consistency_window: float = DEFAULTS["consistency_window"],
        w_novel: float = DEFAULTS["w_novel"],
        w_normal: float = DEFAULTS["w_normal"],
        max_pending: int = DEFAULTS["max_pending"],
        max_clusters: int = DEFAULTS["max_clusters"],
        radius_percentile: float = DEFAULTS["radius_percentile"],
        min_radius: float = DEFAULTS["min_radius"],
        l2_normalize: bool = DEFAULTS["l2_normalize"],
        use_leaky_decay: bool = True,     # False → classic hard-reset-on-normal (ablation)
    ):
        self.latent_dim = latent_dim
        self.novelty_threshold = novelty_threshold
        self.min_count = min_count
        self.consistency_window = consistency_window
        self.w_novel = w_novel
        self.w_normal = w_normal
        self.max_pending = max_pending
        self.max_clusters = max_clusters
        self.radius_percentile = radius_percentile
        self.min_radius = min_radius
        self.l2_normalize = l2_normalize
        self.use_leaky_decay = use_leaky_decay

        # Validate initial state
        initial_centroid = np.asarray(initial_centroid, dtype=np.float32).reshape(-1)
        if initial_centroid.shape[0] != latent_dim:
            raise ValueError(
                f"initial_centroid has shape {initial_centroid.shape} "
                f"but latent_dim is {latent_dim}"
            )

        # Cluster storage (parallel lists — small so no fancy data structures needed).
        # Centroid is kept on the unit sphere only when l2_normalize=True (matches
        # L2-normalized observation space). For raw-scale signals (scalar recon
        # error), normalization would collapse all positive magnitudes to 1.0 and
        # destroy the mean, so we store the raw centroid instead.
        c0 = self._maybe_normalize(initial_centroid)
        self._centroids: list[np.ndarray] = [c0]
        self._radii: list[float] = [max(float(initial_radius), self.min_radius)]
        self._member_counts: list[int] = [1]
        self._last_updated: list[int] = [0]

        # Pending-novel queue (observations that didn't fit any cluster)
        self._pending: deque = deque(maxlen=max_pending)
        self._pending_counter: float = 0.0

        # Tick counter for LRU and bookkeeping
        self._tick: int = 0

        # Stats for logging / debugging
        self._n_observations: int = 0
        self._n_spawns: int = 0
        self._spawn_history: list[dict] = []

    # ------------------------------------------------------------------
    # Classmethods: three ways to construct
    # ------------------------------------------------------------------

    @classmethod
    def cold_start(
        cls,
        latents: np.ndarray,
        **kwargs,
    ) -> "NCMDiscriminator":
        """
        PRIMARY CONSTRUCTOR. Single-cluster init at the centroid of the
        pretraining latents. Matches the streaming-clustering convention
        (DenStream, DP-Means) of not predefining the number of clusters —
        new ones emerge via the spawn rule as the system encounters distinct
        operating regimes.

        Args:
            latents: (N, latent_dim) array of L2-normalized mean-pooled
                encoder outputs on the pretraining set.
            **kwargs: any other NCMDiscriminator constructor arg.
        """
        latents = np.asarray(latents, dtype=np.float32)
        if latents.ndim != 2:
            raise ValueError(f"latents must be (N, D); got {latents.shape}")

        # Resolve l2_normalize before using it (don't .pop() it — the
        # constructor still needs it so it knows how to handle future updates).
        l2_normalize = kwargs.get("l2_normalize", cls.DEFAULTS["l2_normalize"])

        centroid = latents.mean(axis=0)
        if l2_normalize:
            # Unit-sphere alignment with the L2-normalized observations.
            centroid = cls._l2_normalize(centroid)
        # else: keep the raw mean so magnitude information is preserved
        # (required for scalar recon_error signals where the centroid IS
        # the baseline value we're measuring deviations from).

        # Initial radius = p95 of training-point distances from centroid.
        distances = np.linalg.norm(latents - centroid, axis=1)
        radius = float(np.percentile(
            distances,
            kwargs.pop("radius_percentile", cls.DEFAULTS["radius_percentile"]),
        ))

        return cls(
            latent_dim=latents.shape[1],
            initial_centroid=centroid,
            initial_radius=radius,
            **kwargs,
        )

    @classmethod
    def fit_from_latents(
        cls,
        latents: np.ndarray,
        k: int = 3,
        random_state: int = 42,
        **kwargs,
    ) -> "NCMDiscriminator":
        """
        ABLATION-ONLY CONSTRUCTOR. Warm-starts NCM with k clusters from
        k-means on the pretraining latents. Used to produce the sensitivity
        row in the paper's appendix ablation table.

        NOT the primary deployment method. Prefer `cold_start`.
        """
        from sklearn.cluster import KMeans  # local import to keep sklearn optional

        latents = np.asarray(latents, dtype=np.float32)
        if latents.ndim != 2:
            raise ValueError(f"latents must be (N, D); got {latents.shape}")

        km = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(latents)

        # Build the discriminator with the FIRST cluster as the __init__ seed,
        # then manually inject the remaining clusters so they share the same
        # radius-fitting path.
        rp = kwargs.get("radius_percentile", cls.DEFAULTS["radius_percentile"])

        centroids_norm = [cls._l2_normalize(c) for c in km.cluster_centers_]
        radii = []
        for i in range(k):
            members = latents[km.labels_ == i]
            if len(members) == 0:
                radii.append(cls.DEFAULTS["min_radius"])
                continue
            d = np.linalg.norm(members - centroids_norm[i], axis=1)
            radii.append(float(np.percentile(d, rp)))

        ncm = cls(
            latent_dim=latents.shape[1],
            initial_centroid=centroids_norm[0],
            initial_radius=radii[0],
            **kwargs,
        )
        for i in range(1, k):
            ncm._centroids.append(centroids_norm[i])
            ncm._radii.append(max(radii[i], ncm.min_radius))
            ncm._member_counts.append(int((km.labels_ == i).sum()))
            ncm._last_updated.append(0)

        return ncm

    @classmethod
    def fit_with_silhouette(
        cls,
        latents: np.ndarray,
        k_candidates: Sequence[int] = (2, 3, 4, 5, 6, 8, 10),
        sample_size: int = 2000,
        random_state: int = 42,
        **kwargs,
    ) -> "NCMDiscriminator":
        """
        ABLATION-ONLY CONSTRUCTOR. Picks k via silhouette-score sweep on a
        subsample, then calls `fit_from_latents(k=best_k)`. Used to produce
        the "silhouette-selected k" row in the paper's appendix ablation.

        NOT the primary deployment method. Prefer `cold_start`.
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        latents = np.asarray(latents, dtype=np.float32)
        rng = np.random.default_rng(random_state)

        # Downsample for silhouette computation (O(n^2) per k)
        if latents.shape[0] > sample_size:
            idx = rng.choice(latents.shape[0], sample_size, replace=False)
            sample = latents[idx]
        else:
            sample = latents

        scores = {}
        for k in k_candidates:
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(sample)
            scores[k] = silhouette_score(sample, km.labels_)

        best_k = max(scores, key=scores.get)
        ncm = cls.fit_from_latents(latents, k=best_k, random_state=random_state, **kwargs)
        ncm._selected_k = best_k
        ncm._silhouette_scores = scores
        return ncm

    # ------------------------------------------------------------------
    # Public observation API
    # ------------------------------------------------------------------

    def observe(self, latent: np.ndarray) -> dict:
        """
        Process one new observation. Returns a decision dict:

            {
                "distance_to_nearest": float,
                "nearest_cluster_id":  int,
                "is_novel":            bool,
                "assigned_cluster_id": int | None,   # None if pending
                "pending_counter":     float,
                "pending_count":       int,
                "spawned_new_cluster": bool,
                "spawned_cluster_id":  int | None,
                "n_clusters":          int,
            }
        """
        latent = np.asarray(latent, dtype=np.float32).reshape(-1)
        self._tick += 1
        self._n_observations += 1

        d, nearest_id = self._nearest(latent)
        novelty_bound = self.novelty_threshold * self._radii[nearest_id]
        is_novel = d > novelty_bound

        result: dict = {
            "distance_to_nearest": float(d),
            "nearest_cluster_id": int(nearest_id),
            "is_novel": bool(is_novel),
            "assigned_cluster_id": None,
            "pending_counter": 0.0,
            "pending_count": 0,
            "spawned_new_cluster": False,
            "spawned_cluster_id": None,
            "n_clusters": len(self._centroids),
        }

        if not is_novel:
            # Assign to nearest cluster; update its centroid and radius.
            self._update_cluster(nearest_id, latent, d)
            self._decay_pending()
            result["assigned_cluster_id"] = int(nearest_id)
            result["pending_counter"] = float(self._pending_counter)
            result["pending_count"] = len(self._pending)
            return result

        # Novel observation → pending queue + counter increment
        self._pending.append(latent)
        self._pending_counter += self.w_novel

        # Check spawn conditions: enough + coherent
        if self._pending_counter >= self.min_count and self._pending_is_coherent():
            spawned_id = self._spawn_cluster()
            result["spawned_new_cluster"] = True
            result["spawned_cluster_id"] = spawned_id
            result["assigned_cluster_id"] = spawned_id
            result["n_clusters"] = len(self._centroids)
            # pending is cleared inside _spawn_cluster
        elif len(self._pending) >= self.max_pending:
            # Novel but not coherent — looks like scattered anomalies.
            # Ageing out the oldest one is implicit in deque(maxlen=max_pending).
            pass

        result["pending_counter"] = float(self._pending_counter)
        result["pending_count"] = len(self._pending)
        return result

    def score(self, latent: np.ndarray) -> float:
        """
        Return distance to nearest cluster centroid without updating state.
        Used by the replay buffer's AND gate.
        """
        latent = np.asarray(latent, dtype=np.float32).reshape(-1)
        d, _ = self._nearest(latent)
        return float(d)

    # ------------------------------------------------------------------
    # Public inspection API
    # ------------------------------------------------------------------

    @property
    def n_clusters(self) -> int:
        return len(self._centroids)

    @property
    def memory_bytes(self) -> int:
        """
        Honest on-chip memory footprint for an MCU deployment.
        Counts the centroids, radii, metadata, and the pending buffer.
        """
        bytes_per_cluster = (
            self.latent_dim * 4  # centroid, float32
            + 4                   # radius, float32
            + 4                   # member_count, int32
            + 4                   # last_updated_tick, int32
        )
        clusters_bytes = self.max_clusters * bytes_per_cluster
        pending_bytes = self.max_pending * self.latent_dim * 4
        return clusters_bytes + pending_bytes

    def get_clusters(self) -> list[dict]:
        """Introspection: snapshot of all current clusters."""
        return [
            {
                "id": i,
                "centroid": c.copy(),
                "radius": float(r),
                "member_count": int(m),
                "last_updated": int(u),
            }
            for i, (c, r, m, u) in enumerate(
                zip(self._centroids, self._radii, self._member_counts, self._last_updated)
            )
        ]

    def stats(self) -> dict:
        return {
            "n_clusters": len(self._centroids),
            "n_observations": self._n_observations,
            "n_spawns": self._n_spawns,
            "pending_count": len(self._pending),
            "pending_counter": float(self._pending_counter),
            "tick": self._tick,
            "memory_bytes": self.memory_bytes,
            "spawn_history": list(self._spawn_history),
        }

    # ------------------------------------------------------------------
    # Internal: nearest-cluster lookup
    # ------------------------------------------------------------------

    def _nearest(self, latent: np.ndarray) -> tuple[float, int]:
        """Return (distance, index) of the nearest cluster centroid."""
        # Stack centroids and vectorize distance computation.
        C = np.stack(self._centroids, axis=0)          # (K, D)
        diffs = C - latent[np.newaxis, :]               # (K, D)
        dists = np.linalg.norm(diffs, axis=1)           # (K,)
        idx = int(np.argmin(dists))
        return float(dists[idx]), idx

    # ------------------------------------------------------------------
    # Internal: cluster update (incremental centroid + radius)
    # ------------------------------------------------------------------

    def _update_cluster(self, cid: int, latent: np.ndarray, distance: float) -> None:
        """
        Online update: centroid becomes the running mean of its members,
        re-normalized only if l2_normalize=True (unit-sphere mode).
        Radius uses an EWMA of distances (approximates the p95 cheaply).
        """
        n = self._member_counts[cid]
        self._centroids[cid] = self._maybe_normalize(
            (self._centroids[cid] * n + latent) / (n + 1)
        )
        self._member_counts[cid] = n + 1
        self._last_updated[cid] = self._tick

        # Radius: exponential moving average toward the p95 target.
        # Simple approximation: nudge radius if this distance would be in the tail.
        # Keeps r stable while letting it drift as the cluster evolves.
        alpha = 0.05
        if distance > self._radii[cid]:
            # New distance is in the tail; radius grows
            self._radii[cid] = max(
                (1 - alpha) * self._radii[cid] + alpha * distance,
                self.min_radius,
            )
        # Shrinking radius is left alone (conservative; prevents spurious contraction)

    # ------------------------------------------------------------------
    # Internal: pending queue / CUSUM-style decay
    # ------------------------------------------------------------------

    def _decay_pending(self) -> None:
        if self.use_leaky_decay:
            # Leaky decay: subtract w_normal, floor at 0.
            self._pending_counter = max(0.0, self._pending_counter - self.w_normal)
            # If counter hits 0 and pending is non-empty, shed oldest pending
            # so the queue doesn't accumulate stale entries.
            if self._pending_counter == 0.0 and self._pending:
                self._pending.popleft()
        else:
            # Hard reset (ablation variant). Classic one-stray-normal-wipes-all.
            self._pending_counter = 0.0
            self._pending.clear()

    def _pending_is_coherent(self) -> bool:
        """
        Coherence gate: pending observations must cluster together, encoded
        as max pairwise distance ≤ `consistency_window × reference_radius`.

        The reference radius is the maximum existing cluster radius, so the
        bound scales with the typical "cluster diameter" of the problem.
        A pending queue whose own spread fits within a few existing-cluster
        diameters looks like a sustained new regime; one whose spread is
        many cluster-diameters wide looks like scattered anomalies and is
        refused — exactly the double-gate intent, but now scale-invariant
        across signal types (unit-sphere latents vs scalar recon error).
        """
        if len(self._pending) < 2:
            return True

        P = np.stack(list(self._pending), axis=0)    # (M, D)
        # Pairwise distance matrix via broadcasting. O(M^2 D); M≤max_pending so small.
        diffs = P[:, np.newaxis, :] - P[np.newaxis, :, :]
        pair_dists = np.linalg.norm(diffs, axis=2)

        # Radius-relative bound. Reference = largest existing cluster radius,
        # so the acceptance region scales with the problem's natural cluster
        # scale, not an absolute constant tuned for one geometry.
        reference_radius = max(self._radii)
        bound = self.consistency_window * reference_radius
        return bool(pair_dists.max() <= bound)

    # ------------------------------------------------------------------
    # Internal: cluster spawn + LRU eviction
    # ------------------------------------------------------------------

    def _spawn_cluster(self) -> int:
        """Create a new cluster from the pending queue; LRU-evict if capped."""
        P = np.stack(list(self._pending), axis=0)
        new_centroid = self._maybe_normalize(P.mean(axis=0))
        distances = np.linalg.norm(P - new_centroid, axis=1)
        new_radius = max(
            float(np.percentile(distances, self.radius_percentile)),
            self.min_radius,
        )

        # LRU eviction if at capacity
        if len(self._centroids) >= self.max_clusters:
            evict_id = int(np.argmin(self._last_updated))
            self._centroids.pop(evict_id)
            self._radii.pop(evict_id)
            self._member_counts.pop(evict_id)
            self._last_updated.pop(evict_id)

        self._centroids.append(new_centroid)
        self._radii.append(new_radius)
        self._member_counts.append(len(P))
        self._last_updated.append(self._tick)

        new_id = len(self._centroids) - 1

        # Record for research log / plotting
        self._n_spawns += 1
        self._spawn_history.append({
            "tick": self._tick,
            "cluster_id": new_id,
            "radius": new_radius,
            "members_at_spawn": len(P),
            "n_clusters_after": len(self._centroids),
        })

        # Reset pending state
        self._pending.clear()
        self._pending_counter = 0.0

        return new_id

    # ------------------------------------------------------------------
    # Internal: L2 normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _l2_normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        n = np.linalg.norm(v)
        if n < eps:
            return v
        return v / n

    def _maybe_normalize(self, v: np.ndarray) -> np.ndarray:
        """
        Apply L2 normalization only when operating on unit-sphere latents.
        For raw-scale scalar signals (recon_error), returns the input unchanged
        so the centroid retains its physical magnitude.
        """
        return self._l2_normalize(v) if self.l2_normalize else np.asarray(v, dtype=np.float32)

    # ------------------------------------------------------------------
    # Serialization — checkpoint and resume
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        """
        Complete snapshot of NCM state for checkpointing. Includes the
        config so load_state_dict can validate compatibility.
        """
        return {
            "config": {
                "latent_dim": int(self.latent_dim),
                "novelty_threshold": float(self.novelty_threshold),
                "min_count": float(self.min_count),
                "consistency_window": float(self.consistency_window),
                "w_novel": float(self.w_novel),
                "w_normal": float(self.w_normal),
                "max_pending": int(self.max_pending),
                "max_clusters": int(self.max_clusters),
                "radius_percentile": float(self.radius_percentile),
                "min_radius": float(self.min_radius),
                "l2_normalize": bool(self.l2_normalize),
                "use_leaky_decay": bool(self.use_leaky_decay),
            },
            # Cluster state (lists of arrays / scalars)
            "centroids": [c.copy() for c in self._centroids],
            "radii": [float(r) for r in self._radii],
            "member_counts": [int(m) for m in self._member_counts],
            "last_updated": [int(u) for u in self._last_updated],
            # Pending state
            "pending": [p.copy() for p in self._pending],
            "pending_counter": float(self._pending_counter),
            # Bookkeeping
            "tick": int(self._tick),
            "n_observations": int(self._n_observations),
            "n_spawns": int(self._n_spawns),
            "spawn_history": list(self._spawn_history),
        }

    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        """
        Restore state from state_dict(). strict=True validates config match.
        """
        if strict:
            for k, expected in state["config"].items():
                actual = getattr(self, k)
                if actual != expected:
                    raise ValueError(
                        f"NCM config mismatch on reload: "
                        f"saved {k}={expected!r}, current {k}={actual!r}. "
                        f"Pass strict=False to override (risky)."
                    )

        self._centroids = [
            np.asarray(c, dtype=np.float32).copy() for c in state["centroids"]
        ]
        self._radii = [float(r) for r in state["radii"]]
        self._member_counts = [int(m) for m in state["member_counts"]]
        self._last_updated = [int(u) for u in state["last_updated"]]
        self._pending = deque(
            [np.asarray(p, dtype=np.float32).copy() for p in state["pending"]],
            maxlen=self.max_pending,
        )
        self._pending_counter = float(state["pending_counter"])
        self._tick = int(state["tick"])
        self._n_observations = int(state["n_observations"])
        self._n_spawns = int(state["n_spawns"])
        self._spawn_history = list(state["spawn_history"])


# -------------------------------------------------------------------
# Sanity test — run this file directly
# -------------------------------------------------------------------

def _make_synthetic_cluster(
    center: np.ndarray, radius: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate n unit-sphere points clustered around `center`."""
    d = center.shape[0]
    noise = rng.normal(0, radius, size=(n, d))
    pts = center[np.newaxis, :] + noise
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    D = 16

    print("=" * 70)
    print("NCMDiscriminator sanity check")
    print("=" * 70)

    # Pretrain: one normal regime
    center_A = np.array([1.0] + [0.0] * (D - 1))
    center_A = center_A / np.linalg.norm(center_A)
    train_latents = _make_synthetic_cluster(center_A, radius=0.1, n=500, rng=rng)

    ncm = NCMDiscriminator.cold_start(
        train_latents,
        novelty_threshold=2.0,
        min_count=20,
        consistency_window=1.5,
    )

    print(f"\nInitialized (cold_start):")
    print(f"  n_clusters:     {ncm.n_clusters}")
    print(f"  initial radius: {ncm._radii[0]:.4f}")
    print(f"  memory bytes:   {ncm.memory_bytes}")

    # --- Test 1: normal observations should all be assigned to cluster 0, no spawn ---
    print("\n--- Test 1: 100 normal observations → should all assign to cluster 0 ---")
    normal_stream = _make_synthetic_cluster(center_A, radius=0.08, n=100, rng=rng)
    assigns, spawns = 0, 0
    for z in normal_stream:
        r = ncm.observe(z)
        if r["assigned_cluster_id"] == 0:
            assigns += 1
        if r["spawned_new_cluster"]:
            spawns += 1
    print(f"  assigned to cluster 0: {assigns}/100")
    print(f"  spawns:                 {spawns}  (expected: 0)")

    # --- Test 2: isolated outliers (scattered) should NOT trigger spawn ---
    print("\n--- Test 2: 30 scattered outliers (incoherent) → should NOT spawn ---")
    scattered = rng.normal(0, 1, size=(30, D))
    scattered = scattered / np.linalg.norm(scattered, axis=1, keepdims=True)
    spawns_before = ncm._n_spawns
    for z in scattered:
        ncm.observe(z)
    spawns_after = ncm._n_spawns
    print(f"  spawns during scattered stream: {spawns_after - spawns_before}  (expected: 0)")
    print(f"  pending count at end:           {len(ncm._pending)}")

    # --- Test 3: sustained coherent drift SHOULD trigger spawn ---
    # Use a FRESH NCM so Test 2's scattered-outliers state doesn't poison pending.
    # (This itself validates the "coherence gate refuses to spawn on incoherent
    # pending" property — the prior test's scattered state would block spawning.)
    print("\n--- Test 3: 40 coherent-drift observations → should spawn 1 new cluster ---")
    print("     (using fresh NCM; see note in docstring about state recovery) ")
    ncm3 = NCMDiscriminator.cold_start(
        train_latents,
        novelty_threshold=2.0,
        min_count=20,
        consistency_window=1.5,
    )
    center_B = np.zeros(D); center_B[5] = 1.0  # orthogonal to A
    drift_stream = _make_synthetic_cluster(center_B, radius=0.05, n=40, rng=rng)
    spawn_observed_at = None
    for i, z in enumerate(drift_stream):
        r = ncm3.observe(z)
        if r["spawned_new_cluster"] and spawn_observed_at is None:
            spawn_observed_at = i + 1
            print(f"  → spawn at observation {i+1}, cluster id {r['spawned_cluster_id']}")
    print(f"  total spawns: {ncm3._n_spawns}  (expected: 1)")
    print(f"  n_clusters:   {ncm3.n_clusters}  (expected: 2)")

    # --- Test 4: LRU eviction at max_clusters ---
    print("\n--- Test 4: spawn clusters until max_clusters → verify LRU eviction ---")
    ncm2 = NCMDiscriminator.cold_start(
        train_latents,
        max_clusters=3,
        min_count=10,
        consistency_window=2.0,  # looser for synthetic test
    )
    centers_for_eviction = []
    for seed_offset in range(5):
        c = np.zeros(D); c[seed_offset + 1] = 1.0
        centers_for_eviction.append(c)
    for i, center in enumerate(centers_for_eviction):
        stream = _make_synthetic_cluster(center, radius=0.03, n=20, rng=rng)
        for z in stream:
            ncm2.observe(z)
        print(f"  after drift #{i+1}: n_clusters = {ncm2.n_clusters}, "
              f"last spawns = {len(ncm2._spawn_history)}")
    print(f"  final n_clusters: {ncm2.n_clusters}  (expected: 3, capped)")

    # --- Test 5: ablation constructors load without crashing ---
    print("\n--- Test 5: ablation constructors ---")
    ncm_k3 = NCMDiscriminator.fit_from_latents(train_latents, k=3)
    print(f"  fit_from_latents(k=3) → n_clusters: {ncm_k3.n_clusters}")

    try:
        ncm_sil = NCMDiscriminator.fit_with_silhouette(
            train_latents, k_candidates=(2, 3, 4)
        )
        print(f"  fit_with_silhouette → selected k = {ncm_sil._selected_k}")
        print(f"  silhouette scores: {ncm_sil._silhouette_scores}")
    except ImportError:
        print("  fit_with_silhouette → skipped (sklearn unavailable)")

    # --- Test 6: score() is non-mutating ---
    print("\n--- Test 6: score() does not mutate state ---")
    probe = _make_synthetic_cluster(center_A, radius=0.05, n=1, rng=rng)[0]
    s_before = ncm.stats()
    _ = ncm.score(probe)
    s_after = ncm.stats()
    non_mutating = all(
        s_before[k] == s_after[k]
        for k in ("n_clusters", "n_observations", "n_spawns", "pending_count", "tick")
    )
    print(f"  state unchanged after score():  {non_mutating}  (expected: True)")

    # --- Test 7: memory accounting ---
    print("\n--- Test 7: memory accounting ---")
    final = NCMDiscriminator.cold_start(train_latents, max_clusters=10, max_pending=20)
    print(f"  max_clusters=10, max_pending=20, latent_dim=16")
    print(f"  memory_bytes: {final.memory_bytes} ({final.memory_bytes/1024:.2f} KB)")
    print(f"  expected ~2 KB: 10×(16×4+12) + 20×16×4 = {10*(16*4+12) + 20*16*4}")

    # --- Test 8: state_dict / load_state_dict round-trip ---
    print("\n--- Test 8: checkpoint round-trip (state_dict → load_state_dict) ---")
    ncm_a = NCMDiscriminator.cold_start(
        train_latents,
        novelty_threshold=2.0, min_count=15, consistency_window=1.5,
    )
    # Push coherent drift to force a spawn, then some scattered obs
    for z in _make_synthetic_cluster(center_B, radius=0.05, n=30, rng=rng):
        ncm_a.observe(z)
    for z in rng.normal(0, 1, size=(10, D)):
        ncm_a.observe(z / np.linalg.norm(z))

    saved = ncm_a.state_dict()
    # Fresh instance with matching config
    ncm_b = NCMDiscriminator.cold_start(
        train_latents,
        novelty_threshold=2.0, min_count=15, consistency_window=1.5,
    )
    ncm_b.load_state_dict(saved)

    state_a = ncm_a.state_dict()
    state_b = ncm_b.state_dict()
    centroids_match = all(
        np.allclose(ca, cb)
        for ca, cb in zip(state_a["centroids"], state_b["centroids"])
    )
    pending_match = all(
        np.allclose(pa, pb) for pa, pb in zip(state_a["pending"], state_b["pending"])
    )
    scalars_match = all(
        state_a[k] == state_b[k]
        for k in ("radii", "pending_counter", "tick", "n_observations", "n_spawns")
    )
    print(f"  centroids match:      {centroids_match}  (expected: True)")
    print(f"  pending match:        {pending_match}  (expected: True)")
    print(f"  scalar state match:   {scalars_match}  (expected: True)")

    # Strict mismatch detection
    ncm_wrong = NCMDiscriminator.cold_start(
        train_latents,
        novelty_threshold=3.0,  # different!
        min_count=15, consistency_window=1.5,
    )
    try:
        ncm_wrong.load_state_dict(saved, strict=True)
        print("  strict mismatch detection: FAILED (no error raised)")
    except ValueError as e:
        print(f"  strict mismatch detection: OK ({str(e).split('.')[0][:60]}...)")

    print("\n" + "=" * 70)
    print("NCM sanity check complete.")
    print("=" * 70)