"""
body.py
=======
Voxel-body genome for the 2-D debris-cleanup environment.

This module defines ``BodyGenome``: the 2-D genome used by the original
starter-repo evolution loop (``evolution.py`` / ``env.py``).

It now integrates with ``representation.py`` so that:
  * ``repair_or_penalize()`` uses the proper LCC algorithm.
  * ``random()`` accepts an optional ``density`` parameter.
  * A ``to_3d()`` helper lets the body be passed to the 3-D simulator.

Material codes  (matching representation.py for consistency):
    0 = empty
    1 = passive tissue
    2 = contractile tissue  (active, phase 0)
    3 = ciliated / propulsive tissue  (active, phase π)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import label as _scipy_label


@dataclass
class BodyGenome:
    """2-D voxel genome for the cleanup environment.

    Attributes
    ----------
    voxels:
        2-D integer array of shape ``(height, width)`` with dtype int8.
        Values are in ``{0, 1, 2, 3}`` (empty / passive / contractile /
        propulsive).
    """

    voxels: np.ndarray

    # ── Construction ─────────────────────────────────────────────────────────

    @classmethod
    def random(
        cls,
        width: int,
        height: int,
        rng: np.random.Generator,
        density: float = 0.40,
    ) -> "BodyGenome":
        """Return a random genome with approximately ``density`` filled voxels.

        Parameters
        ----------
        width, height:
            Grid dimensions.
        rng:
            NumPy random generator (for reproducibility).
        density:
            Fraction of voxels that are non-empty.  The remaining
            ``1 - density`` fraction is set to 0 (empty).  Filled voxels
            are distributed equally among materials 1, 2, and 3.

        Notes
        -----
        The centre voxel is always forced to be at least passive (≥1) so
        that every random genome has at least one non-empty voxel.
        """
        empty_prob = 1.0 - density
        mat_prob   = density / 3.0   # equal split among materials 1, 2, 3
        voxels = rng.choice(
            [0, 1, 2, 3],
            size=(height, width),
            p=[empty_prob, mat_prob, mat_prob, mat_prob],
        )
        # Guarantee at least one non-empty voxel at the centre
        cy, cx = height // 2, width // 2
        voxels[cy, cx] = max(int(voxels[cy, cx]), 1)
        return cls(voxels=voxels.astype(np.int8))

    # ── Mutation ─────────────────────────────────────────────────────────────

    def mutate(self, rate: float, rng: np.random.Generator) -> "BodyGenome":
        """Return a mutated copy: each voxel flipped independently with prob=rate."""
        child = self.voxels.copy()
        mask  = rng.random(child.shape) < rate
        child[mask] = rng.integers(0, 4, size=mask.sum())
        # Keep centre voxel non-empty to maintain body viability
        cy, cx = child.shape[0] // 2, child.shape[1] // 2
        child[cy, cx] = max(int(child[cy, cx]), 1)
        return BodyGenome(child)

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def mass(self) -> float:
        """Number of non-empty voxels (proxy for physical mass)."""
        return float(np.count_nonzero(self.voxels))

    @property
    def actuator_count(self) -> int:
        """Number of active (contractile + propulsive) voxels."""
        return int(np.count_nonzero(self.voxels >= 2))

    @property
    def density(self) -> float:
        """Fraction of voxels that are non-empty."""
        return self.mass / self.voxels.size

    @property
    def active_to_passive_ratio(self) -> float:
        """Ratio of active voxels to passive voxels (for morphological analysis)."""
        n_passive = int(np.count_nonzero(self.voxels == 1))
        return self.actuator_count / max(n_passive, 1)

    # ── Connectivity ─────────────────────────────────────────────────────────

    def is_connected(self) -> bool:
        """Return True iff all non-empty voxels form one connected component.

        Uses flood-fill (BFS) — identical to the original implementation but
        now clearly separated from the repair logic.
        """
        occupied = self.voxels > 0
        if not occupied.any():
            return False
        start = tuple(np.argwhere(occupied)[0])
        stack, seen = [start], {start}
        while stack:
            r, c = stack.pop()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < occupied.shape[0] and
                        0 <= nc < occupied.shape[1] and
                        occupied[nr, nc] and (nr, nc) not in seen):
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        return len(seen) == int(occupied.sum())

    def repair_or_penalize(self) -> "BodyGenome":
        """Return a copy with only the largest connected component.

        Algorithm
        ---------
        1. Build a binary occupancy mask.
        2. Label each connected region with ``scipy.ndimage.label``
           (4-connectivity for 2-D).
        3. Keep only the region with the most voxels; zero-out all others.

        This implements the "LCC repair" strategy from the Xenobot paper.
        It ensures that the simulator never receives a fragmented body.

        Returns
        -------
        BodyGenome
            A new BodyGenome whose voxels contain only the dominant cluster.
            If the genome is entirely empty, returns a copy of self unchanged.

        Examples
        --------
        >>> import numpy as np
        >>> # Two islands — a 1-voxel island and a 4-voxel island
        >>> v = np.array([[1, 0, 0, 0],
        ...               [0, 0, 2, 2],
        ...               [0, 0, 2, 2]], dtype=np.int8)
        >>> bg = BodyGenome(v).repair_or_penalize()
        >>> bg.voxels[0, 0]   # small island removed
        0
        >>> bg.voxels[1, 2]   # large island kept
        2
        """
        filled = (self.voxels > 0).astype(np.int8)

        if filled.sum() == 0:
            return BodyGenome(self.voxels.copy())

        labeled_array, n_features = _scipy_label(filled)

        if n_features == 1:
            # Already a single component — fast path
            return BodyGenome(self.voxels.copy())

        # Find the label with the most voxels
        # scipy.ndimage.label uses 1-based labels (0 = background)
        component_sizes = [
            int((labeled_array == label_id).sum())
            for label_id in range(1, n_features + 1)
        ]
        dominant_label = int(np.argmax(component_sizes)) + 1

        # Zero-out all voxels not in the dominant component
        repaired = self.voxels.copy()
        repaired[labeled_array != dominant_label] = 0
        return BodyGenome(repaired)

    # ── Conversion ───────────────────────────────────────────────────────────

    def to_3d(self, depth: int = 1) -> np.ndarray:
        """Expand this 2-D genome to a 3-D array of shape (height, width, depth).

        Useful for passing a 2-D starter-repo genome to the 3-D
        ``evaluate_genome()`` function in ``fitness.py``.

        Parameters
        ----------
        depth:
            Number of Z-layers to repeat.  Default 1 gives a flat slab.
        """
        return np.repeat(self.voxels[:, :, np.newaxis], depth, axis=2)

    # ── Display ──────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        h, w = self.voxels.shape
        return (
            f"BodyGenome({h}×{w}, "
            f"mass={int(self.mass)}, "
            f"actuators={self.actuator_count}, "
            f"connected={self.is_connected()})"
        )
