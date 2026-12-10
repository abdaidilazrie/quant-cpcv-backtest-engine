import numpy as np
from src.metrics import deflated_sharpe_ratio, expected_max_sharpe


def test_expected_max_sharpe_increases_with_trials():
    rng = np.random.default_rng(9)
    trials = rng.normal(0.0, 0.02, size=200)

    sr0_10 = expected_max_sharpe(trials, num_trials=10)
    sr0_200 = expected_max_sharpe(trials, num_trials=200)
    assert sr0_200 > sr0_10 > 0.0


def test_dsr_penalizes_spurious_selection():
    rng = np.random.default_rng(77)
    # Zero-alpha noisy return stream with modest lucky sample mean
    noisy_returns = rng.normal(0.0004, 0.02, size=1000)
    trial_sharpes = rng.normal(0.0, 0.025, size=150)

    res = deflated_sharpe_ratio(
        selected_returns=noisy_returns,
        all_trial_sharpes=trial_sharpes,
        num_trials=150,
    )
    assert res["deflated_sharpe_ratio"] < 0.95
    assert res["passes_95_confidence"] is False
