from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import polars as pl

try:
    import arcticdb as adb

    HAS_ARCTICDB = True
except ImportError:
    adb = None
    HAS_ARCTICDB = False

DEFAULT_STORE_DIR = Path(__file__).resolve().parent.parent / "data" / "market_store"


def generate_regime_switching_ohlcv(
    symbol: str = "BTCUSDT",
    n_bars: int = 8760,
    seed: int = 42,
) -> pl.DataFrame:
    """
    Generate realistic hourly multi-regime OHLCV bars featuring:
      - Persistent momentum regimes interspersed with mean-reverting chop
      - GARCH-like stochastic volatility clustering
    """
    rng = np.random.default_rng(seed)
    start_dt = datetime(2025, 1, 1, 0, 0, 0)
    timestamps = [start_dt + timedelta(hours=i) for i in range(n_bars)]

    log_returns = np.zeros(n_bars, dtype=np.float64)
    sigma = np.zeros(n_bars, dtype=np.float64)
    regime = np.zeros(n_bars, dtype=np.int32)

    cur_regime = 0  # 0: trend-persistence, 1: mean-reverting high-vol
    cur_var = 0.0045 ** 2

    for t in range(1, n_bars):
        if rng.random() < 0.015:
            cur_regime = 1 - cur_regime
        regime[t] = cur_regime

        shock = rng.standard_normal()
        omega = 1.5e-6 if cur_regime == 0 else 6.0e-6
        alpha = 0.09
        beta = 0.88
        cur_var = omega + alpha * (log_returns[t - 1] ** 2) + beta * cur_var
        cur_sigma = float(np.sqrt(cur_var))
        sigma[t] = cur_sigma

        if cur_regime == 0:
            drift = 0.00018 + 0.14 * log_returns[t - 1]
        else:
            drift = -0.18 * log_returns[t - 1]

        log_returns[t] = drift + cur_sigma * shock

    base_price = {"BTCUSDT": 65000.0, "ETHUSDT": 3200.0, "SOLUSDT": 145.0}.get(symbol, 100.0)
    close = base_price * np.exp(np.cumsum(log_returns))
    open_p = np.roll(close, 1)
    open_p[0] = base_price

    intrabar_range = np.abs(rng.normal(0.0, 0.65, size=n_bars)) * np.maximum(sigma, 0.003)
    high = np.maximum(open_p, close) * (1.0 + intrabar_range)
    low = np.minimum(open_p, close) * (1.0 - intrabar_range)
    volume = rng.lognormal(mean=7.5, sigma=0.6, size=n_bars) * (1.0 + 35.0 * sigma)

    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": [symbol] * n_bars,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "true_regime": regime,
        }
    )


class ColumnarMarketStore:
    """
    Columnar market data repository backed by ArcticDB (LMDB) when available,
    with seamless Polars Parquet fallback for cross-platform compatibility.
    """

    def __init__(self, store_dir: Path | str = DEFAULT_STORE_DIR) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.backend = "arcticdb" if HAS_ARCTICDB else "polars_parquet"

        if HAS_ARCTICDB:
            uri = f"lmdb://{self.store_dir.as_posix()}/arctic_lmdb"
            self._arctic = adb.Arctic(uri)
            self._lib = self._arctic.get_library("crypto_ohlcv", create_if_missing=True)

    def write_ohlcv(self, symbol: str, df: pl.DataFrame) -> None:
        if HAS_ARCTICDB:
            pdf = df.to_pandas().set_index("timestamp")
            self._lib.write(symbol, pdf)
        else:
            df.write_parquet(self.store_dir / f"{symbol}.parquet")

    def scan_ohlcv(self, symbol: str) -> pl.LazyFrame:
        if HAS_ARCTICDB:
            pdf = self._lib.read(symbol).data.reset_index()
            return pl.from_pandas(pdf).lazy()
        return pl.scan_parquet(self.store_dir / f"{symbol}.parquet")


def build_polars_features(
    lf: pl.LazyFrame,
    fast_window: int = 12,
    slow_window: int = 48,
    vol_window: int = 24,
    vol_target_ann: float = 0.45,
    bars_per_year: float = 8760.0,
) -> pl.DataFrame:
    """
    Construct vectorized log-returns, realized volatility, dual-EMA momentum signal,
    and volatility-targeted position weights using Polars LazyFrame execution.
    """
    ann_factor = float(np.sqrt(bars_per_year))

    df = (
        lf.sort("timestamp")
        .with_columns(
            [
                (pl.col("close") / pl.col("close").shift(1)).log().fill_null(0.0).alias("log_return"),
                pl.col("close").ewm_mean(span=fast_window, adjust=False).alias("ema_fast"),
                pl.col("close").ewm_mean(span=slow_window, adjust=False).alias("ema_slow"),
            ]
        )
        .with_columns(
            [
                pl.col("log_return")
                .rolling_std(window_size=vol_window, min_samples=2)
                .fill_null(0.005)
                .clip(lower_bound=1e-4)
                .alias("realized_vol"),
                ((pl.col("ema_fast") - pl.col("ema_slow")) / pl.col("close")).alias("raw_spread"),
            ]
        )
        .with_columns(
            [
                (pl.col("raw_spread") / pl.col("realized_vol")).tanh().alias("signal"),
            ]
        )
        .with_columns(
            [
                (pl.col("signal") * (vol_target_ann / (pl.col("realized_vol") * ann_factor)))
                .clip(-1.0, 1.0)
                .fill_null(0.0)
                .alias("target_weight"),
            ]
        )
        .collect()
    )
    return df
