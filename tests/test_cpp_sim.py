import numpy as np
from src.simulator import HAS_CPP_ENGINE, run_backtest, run_backtest_python


def test_cpp_matches_python_reference():
    rng = np.random.default_rng(123)
    n = 5000
    returns = rng.normal(0.0001, 0.008, size=n)
    weights = np.clip(rng.normal(0.0, 0.6, size=n), -1.0, 1.0)
    volatility = np.abs(rng.normal(0.007, 0.002, size=n))

    py_out = run_backtest_python(returns, weights, volatility, fee_rate=0.0005, slippage_mult=0.10)
    cpp_out = run_backtest(returns, weights, volatility, fee_rate=0.0005, slippage_mult=0.10)

    assert HAS_CPP_ENGINE is True
    assert np.allclose(cpp_out["net_returns"], py_out["net_returns"], atol=1e-12)
    assert np.allclose(cpp_out["equity_curve"], py_out["equity_curve"], atol=1e-9)
    assert np.isclose(cpp_out["max_drawdown"], py_out["max_drawdown"], atol=1e-12)
    assert np.isclose(cpp_out["sharpe_per_bar"], py_out["sharpe_per_bar"], atol=1e-12)
