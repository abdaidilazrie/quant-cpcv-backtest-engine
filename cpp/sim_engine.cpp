#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace py = pybind11;

using CArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::dict simulate_backtest(
    CArray returns_arr,
    CArray weights_arr,
    CArray volatility_arr,
    double fee_rate = 0.0005,
    double slippage_mult = 0.10,
    double initial_capital = 100000.0
) {
    auto r_buf = returns_arr.request();
    auto w_buf = weights_arr.request();
    auto v_buf = volatility_arr.request();

    if (r_buf.ndim != 1 || w_buf.ndim != 1 || v_buf.ndim != 1) {
        throw std::invalid_argument("returns, weights, and volatility must be 1D arrays.");
    }

    const py::ssize_t n = r_buf.shape[0];
    if (w_buf.shape[0] != n || v_buf.shape[0] != n) {
        throw std::invalid_argument("Input arrays must have identical lengths.");
    }
    if (n == 0) {
        throw std::invalid_argument("Input arrays cannot be empty.");
    }

    const double* ret = static_cast<const double*>(r_buf.ptr);
    const double* target_w = static_cast<const double*>(w_buf.ptr);
    const double* vol = static_cast<const double*>(v_buf.ptr);

    py::array_t<double> net_returns_out(n);
    py::array_t<double> equity_out(n);
    py::array_t<double> turnover_out(n);

    double* net_ret = static_cast<double*>(net_returns_out.request().ptr);
    double* equity = static_cast<double*>(equity_out.request().ptr);
    double* turnover = static_cast<double*>(turnover_out.request().ptr);

    double prev_w = 0.0;
    double cur_equity = initial_capital;
    double peak_equity = initial_capital;
    double max_drawdown = 0.0;

    // Welford's online algorithm for numerical stability in Sharpe calculation
    double mean_r = 0.0;
    double m2_r = 0.0;

    for (py::ssize_t t = 0; t < n; ++t) {
        const double w_t = target_w[t];
        const double dw = std::abs(w_t - prev_w);
        const double cost = dw * (fee_rate + slippage_mult * std::max(0.0, vol[t]));

        // Position held entering bar t earns bar t return minus execution cost
        const double r_net = prev_w * ret[t] - cost;

        cur_equity *= (1.0 + r_net);
        if (cur_equity < 0.0) {
            cur_equity = 0.0;
        }
        if (cur_equity > peak_equity) {
            peak_equity = cur_equity;
        }
        if (peak_equity > 0.0) {
            const double dd = (peak_equity - cur_equity) / peak_equity;
            if (dd > max_drawdown) {
                max_drawdown = dd;
            }
        }

        net_ret[t] = r_net;
        equity[t] = cur_equity;
        turnover[t] = dw;

        const double count = static_cast<double>(t + 1);
        const double delta = r_net - mean_r;
        mean_r += delta / count;
        const double delta2 = r_net - mean_r;
        m2_r += delta * delta2;

        prev_w = w_t;
    }

    double sharpe_per_bar = 0.0;
    if (n > 1 && m2_r > 0.0) {
        const double variance = m2_r / static_cast<double>(n - 1);
        const double std_dev = std::sqrt(variance);
        if (std_dev > 1e-15) {
            sharpe_per_bar = mean_r / std_dev;
        }
    }

    const double total_return = (cur_equity - initial_capital) / initial_capital;

    py::dict result;
    result["net_returns"] = net_returns_out;
    result["equity_curve"] = equity_out;
    result["turnover"] = turnover_out;
    result["total_return"] = total_return;
    result["max_drawdown"] = max_drawdown;
    result["sharpe_per_bar"] = sharpe_per_bar;
    return result;
}

PYBIND11_MODULE(_sim_engine, m) {
    m.doc() = "Compiled C++17 sequential order execution and volatility-slippage simulator";
    m.def(
        "simulate_backtest",
        &simulate_backtest,
        py::arg("returns"),
        py::arg("target_weights"),
        py::arg("volatility"),
        py::arg("fee_rate") = 0.0005,
        py::arg("slippage_mult") = 0.10,
        py::arg("initial_capital") = 100000.0,
        "Run sequential backtest simulation with dynamic volatility slippage."
    );
}
