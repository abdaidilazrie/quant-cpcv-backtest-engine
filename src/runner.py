from __future__ import annotations

from itertools import product
import numpy as np

from src.cpcv import CombinatorialPurgedKFold
from src.metrics import deflated_sharpe_ratio
from src.simulator import HAS_CPP_ENGINE, run_backtest
from src.storage import ColumnarMarketStore, build_polars_features, generate_regime_switching_ohlcv


def run_validation_pipeline() -> dict:
    store = ColumnarMarketStore()
    raw_df = generate_regime_switching_ohlcv(symbol="BTCUSDT", n_bars=8760, seed=42)
    store.write_ohlcv("BTCUSDT", raw_df)
    lf = store.scan_ohlcv("BTCUSDT")

    # Parameter grid: M = 36 configurations
    fast_windows = [6, 12, 24]
    slow_windows = [48, 96, 168, 240]
    vol_targets = [0.30, 0.45, 0.60]
    grid = list(product(fast_windows, slow_windows, vol_targets))

    cpcv = CombinatorialPurgedKFold(
        n_splits=6,
        n_test_splits=2,
        label_horizon=24,
        embargo_pct=0.01,
    )

    trial_sharpes: list[float] = []
    trial_records: list[dict] = []

    for fast_w, slow_w, vol_t in grid:
        feat_df = build_polars_features(
            lf,
            fast_window=fast_w,
            slow_window=slow_w,
            vol_window=24,
            vol_target_ann=vol_t,
        )
        ret = feat_df["log_return"].to_numpy()
        weights = feat_df["target_weight"].to_numpy()
        vol = feat_df["realized_vol"].to_numpy()

        splits = cpcv.split(len(ret))
        oos_sharpes = []
        oos_returns_concat = []

        for _, test_idx in splits:
            res = run_backtest(
                returns=ret[test_idx],
                target_weights=weights[test_idx],
                volatility=vol[test_idx],
                fee_rate=0.0005,
                slippage_mult=0.10,
            )
            oos_sharpes.append(float(res["sharpe_per_bar"]))
            oos_returns_concat.append(res["net_returns"])

        mean_oos_sharpe = float(np.mean(oos_sharpes))
        trial_sharpes.append(mean_oos_sharpe)
        trial_records.append(
            {
                "params": (fast_w, slow_w, vol_t),
                "mean_oos_sharpe": mean_oos_sharpe,
                "oos_returns": np.concatenate(oos_returns_concat),
            }
        )

    # Select best strategy configuration across all M = 36 trials
    best_idx = int(np.argmax(trial_sharpes))
    best = trial_records[best_idx]
    dsr_report = deflated_sharpe_ratio(
        selected_returns=best["oos_returns"],
        all_trial_sharpes=trial_sharpes,
        num_trials=len(grid),
    )

    # Contrast against a pure-noise false-discovery sweep (M = 100 random signals)
    rng = np.random.default_rng(101)
    base_ret = raw_df["close"].pct_change().fill_null(0.0).to_numpy()
    base_vol = np.full_like(base_ret, 0.006)
    noise_sharpes = []
    noise_best_returns = None
    best_noise_sr = -1e9

    for _ in range(100):
        rand_w = rng.choice([-1.0, 0.0, 1.0], size=len(base_ret))
        sim_out = run_backtest(base_ret, rand_w, base_vol, fee_rate=0.0002, slippage_mult=0.05)
        sr_val = float(sim_out["sharpe_per_bar"])
        noise_sharpes.append(sr_val)
        if sr_val > best_noise_sr:
            best_noise_sr = sr_val
            noise_best_returns = sim_out["net_returns"]

    noise_dsr_report = deflated_sharpe_ratio(
        selected_returns=noise_best_returns,
        all_trial_sharpes=noise_sharpes,
        num_trials=100,
    )

    print("=== High-Throughput CPCV & DSR Validation Summary ===")
    print(f"Execution Engine: {'C++17 pybind11 (_sim_engine)' if HAS_CPP_ENGINE else 'Python Fallback'}")
    print(f"Storage Backend: {store.backend}")
    print(f"CPCV Configuration: N={cpcv.n_splits}, k={cpcv.n_test_splits} ({cpcv.num_combinations} splits)")
    print(f"Best Trend Strategy Params (fast, slow, vol_target): {best['params']}")
    print("Best Strategy DSR Metrics:", dsr_report)
    print("\nFalse-Discovery Check (Best of 100 Random Noise Strategies):")
    print("Noise Strategy DSR Metrics:", noise_dsr_report)

    return {
        "cpp_enabled": HAS_CPP_ENGINE,
        "storage_backend": store.backend,
        "best_params": best["params"],
        "strategy_dsr": dsr_report,
        "noise_dsr": noise_dsr_report,
    }


if __name__ == "__main__":
    run_validation_pipeline()
