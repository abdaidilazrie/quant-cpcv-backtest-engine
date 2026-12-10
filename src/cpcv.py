from __future__ import annotations

from itertools import combinations
import math
import numpy as np


class CombinatorialPurgedKFold:
    """
    Combinatorial Purged Cross-Validation (CPCV) splitter with:
      1. C(N, k) combinatorial test-block selections
      2. Forward label-horizon purging before each test block
      3. Post-test embargo buffer to prevent serial-correlation leakage
    """

    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        label_horizon: int = 24,
        embargo_pct: float = 0.01,
    ) -> None:
        if n_splits < 3:
            raise ValueError("n_splits must be at least 3.")
        if not (1 <= n_test_splits < n_splits):
            raise ValueError("n_test_splits must satisfy 1 <= n_test_splits < n_splits.")
        if label_horizon < 0:
            raise ValueError("label_horizon must be non-negative.")
        if not (0.0 <= embargo_pct < 0.25):
            raise ValueError("embargo_pct must be in [0.0, 0.25).")

        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.label_horizon = label_horizon
        self.embargo_pct = embargo_pct

    @property
    def num_combinations(self) -> int:
        return math.comb(self.n_splits, self.n_test_splits)

    def split(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        if n_samples < self.n_splits * 10:
            raise ValueError(f"n_samples={n_samples} too small for n_splits={self.n_splits}.")

        all_indices = np.arange(n_samples, dtype=np.int64)
        blocks = np.array_split(all_indices, self.n_splits)
        embargo_bars = int(math.ceil(n_samples * self.embargo_pct))

        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for test_block_ids in combinations(range(self.n_splits), self.n_test_splits):
            test_indices = np.concatenate([blocks[b] for b in test_block_ids])
            train_mask = np.ones(n_samples, dtype=bool)

            for b in test_block_ids:
                b_start = int(blocks[b][0])
                b_end = int(blocks[b][-1])

                # 1. Exclude the test block itself
                train_mask[b_start : b_end + 1] = False

                # 2. Purge training samples whose label horizon [t, t + label_horizon]
                #    overlaps with the test block [b_start, b_end]
                purge_start = max(0, b_start - self.label_horizon)
                train_mask[purge_start:b_start] = False

                # 3. Apply post-test embargo gap immediately following b_end
                embargo_end = min(n_samples, b_end + 1 + embargo_bars)
                train_mask[b_end + 1 : embargo_end] = False

            train_indices = all_indices[train_mask]
            splits.append((train_indices, test_indices))

        return splits
