from __future__ import annotations

import numpy as np

try:
    import _sim_engine

    HAS_CPP_ENGINE = True
except ImportError:
    _sim_engine = None
    HAS_CPP_ENGINE = False


def run_backtest_python(
    returns: np.ndarray,
    target_weights: np.ndarray,
    volatility: np.ndarray,
    fee_rate: float = 0.0005,
    slippage_mult: float = 0.10,
    initial_capital: float = 100000.0,
) -> dict[str, np.ndarray | float]:
    """Pure-Python reference implementation used for benchmarking and verification."""
    ret = np.asarray(returns, dtype=np.float64)
    w = np.asarray(target_weights, dtype=np.float64)
    vol = np.asarray(volatility, dtype=np.float64)

    n = len(ret)
    net_ret = np.empty(n, dtype=np.float64)
    equity = np.empty(n, dtype=np.float64)
    turnover = np.empty(n, dtype=np.float64)

    prev_w = 0.0
    cur_equity = float(initial_capital)
    peak_equity = float(initial_capital)
    max_drawdown = 0.0

    for t in range(n):
        w_t = float(w[t])
        dw = abs(w_t - prev_w)
        cost = dw * (fee_rate + slippage_mult * max(0.0, float(vol[t])))
        r_net = prev_w * float(ret[t]) - cost

        cur_equity = max(0.0, cur_equity * (1.0 + r_net))
        if cur_equity > peak_equity:
            peak_equity = cur_equity
        if peak_equity > 0.0:
            dd = (peak_equity - cur_equity) / peak_equity
            if dd > max_drawdown:
                max_drawdown = dd

        net_ret[t] = r_net
        equity[t] = cur_equity
        turnover[t] = dw
        prev_w = w_t

    sharpe_per_bar = 0.0
    if n > 1:
        std_dev = float(np.std(net_ret, ddof=1))
        if std_dev > 1e-15:
            sharpe_per_bar = float(np.mean(net_ret)) / std_dev

    return {
        "net_returns": net_ret,
        "equity_curve": equity,
        "turnover": turnover,
        "total_return": (cur_equity - initial_capital) / initial_capital,
        "max_drawdown": max_drawdown,
        "sharpe_per_bar": sharpe_per_bar,
    }


def run_backtest(
    returns: np.ndarray,
    target_weights: np.ndarray,
    volatility: np.ndarray,
    fee_rate: float = 0.0005,
    slippage_mult: float = 0.10,
    initial_capital: float = 100000.0,
) -> dict[str, np.ndarray | float]:
    """Dispatch execution simulation to the compiled C++17 pybind11 engine."""
    if HAS_CPP_ENGINE:
        return _sim_engine.simulate_backtest(
            returns=np.ascontiguousarray(returns, dtype=np.float64),
            target_weights=np.ascontiguousarray(target_weights, dtype=np.float64),
            volatility=np.ascontiguousarray(volatility, dtype=np.float64),
            fee_rate=float(fee_rate),
            slippage_mult=float(slippage_mult),
            initial_capital=float(initial_capital),
        )
    return run_backtest_python(
        returns=returns,
        target_weights=target_weights,
        volatility=volatility,
        fee_rate=fee_rate,
        slippage_mult=slippage_mult,
        initial_capital=initial_capital,
    )
