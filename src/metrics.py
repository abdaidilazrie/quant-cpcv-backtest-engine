from __future__ import annotations

import math
import numpy as np
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


def compute_sharpe_moments(returns: np.ndarray) -> dict[str, float]:
    """Compute non-annualized Sharpe ratio, skewness, and Pearson kurtosis."""
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if n < 3:
        return {"sharpe": 0.0, "skewness": 0.0, "kurtosis": 3.0, "n": float(n)}

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    sharpe = mean_r / std_r if std_r > 1e-15 else 0.0

    skew = float(stats.skew(r, bias=False)) if std_r > 1e-15 else 0.0
    # Pearson kurtosis (Normal = 3.0)
    kurt = float(stats.kurtosis(r, fisher=False, bias=False)) if std_r > 1e-15 else 3.0

    return {
        "sharpe": sharpe,
        "skewness": skew,
        "kurtosis": kurt,
        "n": float(n),
    }


def expected_max_sharpe(
    trial_sharpes: list[float] | np.ndarray,
    num_trials: int | None = None,
) -> float:
    """
    Bailey & Lopez de Prado (2014) expected maximum Sharpe ratio under the null
    across M independent strategy configurations.
    """
    sr_arr = np.asarray(trial_sharpes, dtype=np.float64)
    m = int(num_trials) if num_trials is not None else len(sr_arr)
    if m <= 1 or len(sr_arr) <= 1:
        return 0.0

    sr_var = float(np.var(sr_arr, ddof=1))
    if sr_var <= 1e-18:
        return 0.0

    sr_std = math.sqrt(sr_var)
    z1 = float(stats.norm.ppf(1.0 - 1.0 / m))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (m * math.e)))

    sr_zero = sr_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)
    return float(sr_zero)


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    benchmark_sharpe: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """
    Probabilistic Sharpe Ratio (PSR): probability that true SR exceeds benchmark_sharpe
    given sample length T, skewness, and Pearson kurtosis.
    """
    if n_obs <= 2:
        return 0.0

    denom_sq = 1.0 - skewness * observed_sharpe + ((kurtosis - 1.0) / 4.0) * (observed_sharpe ** 2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_score = ((observed_sharpe - benchmark_sharpe) * math.sqrt(n_obs - 1.0)) / denom
    return float(stats.norm.cdf(z_score))


def deflated_sharpe_ratio(
    selected_returns: np.ndarray,
    all_trial_sharpes: list[float] | np.ndarray,
    num_trials: int | None = None,
    bars_per_year: float = 8760.0,
) -> dict[str, float | bool]:
    """
    Compute the Deflated Sharpe Ratio (DSR) correcting for non-normality and
    multiple-testing selection bias across M backtest trials.
    """
    moments = compute_sharpe_moments(selected_returns)
    sr_hat = moments["sharpe"]
    skew = moments["skewness"]
    kurt = moments["kurtosis"]
    n_obs = int(moments["n"])

    sr_zero = expected_max_sharpe(all_trial_sharpes, num_trials=num_trials)
    dsr = probabilistic_sharpe_ratio(
        observed_sharpe=sr_hat,
        benchmark_sharpe=sr_zero,
        n_obs=n_obs,
        skewness=skew,
        kurtosis=kurt,
    )

    return {
        "observed_sharpe_per_bar": round(sr_hat, 6),
        "annualized_sharpe": round(sr_hat * math.sqrt(bars_per_year), 4),
        "expected_max_null_sharpe": round(sr_zero, 6),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "deflated_sharpe_ratio": round(dsr, 6),
        "passes_95_confidence": bool(dsr >= 0.95),
    }
