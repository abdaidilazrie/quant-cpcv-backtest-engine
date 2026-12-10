import numpy as np
from src.cpcv import CombinatorialPurgedKFold


def test_cpcv_split_count_and_zero_leakage():
    n_samples = 1200
    horizon = 24
    embargo_pct = 0.02  # 24 bars

    cpcv = CombinatorialPurgedKFold(
        n_splits=6,
        n_test_splits=2,
        label_horizon=horizon,
        embargo_pct=embargo_pct,
    )
    splits = cpcv.split(n_samples)
    assert len(splits) == 15  # C(6, 2) = 15

    embargo_bars = int(np.ceil(n_samples * embargo_pct))

    for train_idx, test_idx in splits:
        # Strict disjointness
        assert len(np.intersect1d(train_idx, test_idx)) == 0

        test_set = set(test_idx.tolist())
        for tr in train_idx:
            # 1. Forward label horizon [tr, tr + horizon] cannot enter test_set
            for step in range(horizon + 1):
                assert (tr + step) not in test_set

            # 2. Training sample cannot sit within embargo_bars after any test index
            for lag in range(1, embargo_bars + 1):
                assert (tr - lag) not in test_set
