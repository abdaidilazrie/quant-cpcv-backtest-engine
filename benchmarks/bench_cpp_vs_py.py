from __future__ import annotations

import time
import numpy as np
from src.simulator import HAS_CPP_ENGINE, run_backtest, run_backtest_python


def benchmark(n_bars: int = 1_000_000, n_runs: int = 5) -> None:
    if not HAS_CPP_ENGINE:
        raise RuntimeError(
            "Compiled C++ extension '_sim_engine' not found. "
            "Run 'pip install -e . --no-build-isolation' first."
        )

    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.005, size=n_bars)
    weights = np.tanh(np.cumsum(rng.normal(0.0, 0.05, size=n_bars)))
    volatility = np.abs(rng.normal(0.006, 0.002, size=n_bars))

    # Warm-up
    _ = run_backtest(returns, weights, volatility)

    cpp_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        cpp_res = run_backtest(returns, weights, volatility)
        cpp_times.append(time.perf_counter() - t0)

    py_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        py_res = run_backtest_python(returns, weights, volatility)
        py_times.append(time.perf_counter() - t0)

    assert np.allclose(cpp_res["equity_curve"], py_res["equity_curve"], atol=1e-9)

    cpp_ms = float(np.median(cpp_times)) * 1000.0
    py_ms = float(np.median(py_times)) * 1000.0
    speedup = py_ms / cpp_ms

    print(f"=== Execution Benchmark ({n_bars:,} bars, median of {n_runs} runs) ===")
    print(f"Pure Python Loop:     {py_ms:8.2f} ms  ({n_bars / (py_ms / 1000.0):,.0f} bars/sec)")
    print(f"C++17 pybind11 Core:  {cpp_ms:8.2f} ms  ({n_bars / (cpp_ms / 1000.0):,.0f} bars/sec)")
    print(f"Speedup Factor:       {speedup:8.1f}x")


if __name__ == "__main__":
    benchmark()
