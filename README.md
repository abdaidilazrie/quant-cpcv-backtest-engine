# High-Throughput Statistical Backtesting & Overfitting Validation Suite

A quantitative research and validation engine combining **ArcticDB / Polars** columnar storage, a compiled **C++17 (`pybind11`)** sequential execution simulator, **Combinatorial Purged Cross-Validation (CPCV)**, and **Deflated Sharpe Ratio (DSR)** multiple-testing guards.

## Key Capabilities

* **Compiled C++17 Execution Simulator:** Models path-dependent turnover, transaction fees, and dynamic volatility-adjusted slippage (\$`\text{Cost}_t = |\Delta w_t|(c_{\text{fee}} + c_{\text{slip}}\hat{\sigma}_t)`\$) via `pybind11` with zero Python loop overhead.
* **Columnar Data & Lazy Feature Pipeline:** Uses **ArcticDB (LMDB)** / Parquet storage and **Polars** `LazyFrame` expressions for vectorized log-returns, realized volatility, and volatility-targeted position sizing.
* **Combinatorial Purged Cross-Validation (CPCV):** Evaluates all \$`\binom{N}{k}`\$ combinatorial train/test paths while applying forward label-horizon **purging** and post-test **embargo** buffers to eliminate temporal leakage.
* **Deflated Sharpe Ratio (DSR):** Corrects observed Sharpe ratios for return skewness (\$`\hat{\gamma}_3`$), kurtosis ($`\hat{\gamma}_4`\$), and selection bias across \$`M`\$ tested strategy configurations.

## Project Structure

```text
quant-cpcv-backtest-engine/
├── cpp/
│   └── sim_engine.cpp
├── src/
│   ├── __init__.py
│   ├── storage.py
│   ├── simulator.py
│   ├── cpcv.py
│   ├── metrics.py
│   └── runner.py
├── benchmarks/
│   └── bench_cpp_vs_py.py
├── tests/
│   ├── __init__.py
│   ├── test_cpp_sim.py
│   ├── test_cpcv.py
│   └── test_dsr.py
├── pyproject.toml
├── setup.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e . --no-build-isolation

# 1. Run unit tests (C++ vs Python equivalence, CPCV leakage invariants, DSR math)
pytest -v

# 2. Run 1,000,000-bar C++ vs Pure-Python throughput benchmark
python -m benchmarks.bench_cpp_vs_py

# 3. Run end-to-end Polars + C++ CPCV & DSR strategy sweep
python -m src.runner
```

## Benchmarks & Verification

Verified locally on Windows (`x86_64`, Python 3.14.6, MSVC `C++17` `/O2`):

### 1. Unit Test Suite (`pytest -v`)

* `4 passed` (`test_cpcv_split_count_and_zero_leakage`, `test_cpp_matches_python_reference`, `test_expected_max_sharpe_increases_with_trials`, `test_dsr_penalizes_spurious_selection`).

### 2. 1,000,000-Bar Execution Throughput (`python -m benchmarks.bench_cpp_vs_py`)

Median of 5 runs across 1,000,000 bars:

| Engine | Median Latency | Throughput | Speedup |
| :--- | :--- | :--- | :--- |
| Pure Python Loop | `452.85 ms` | `2,208,250 bars/sec` | `1.0x` |
| **C++17 `pybind11` Core (`_sim_engine`)** | **`6.58 ms`** | **`152,056,565 bars/sec`** | **`68.9x`** |

### 3. End-to-End CPCV & DSR Validation (`python -m src.runner`)

Evaluated across `N = 6, k = 2` (15 combinatorial purged/embargoed splits) on `polars_parquet` storage with `_sim_engine`:

| Validation Scenario | Trials (\$`M`\$) | Observed Sharpe (per bar) | Expected Max Null Sharpe (\$`SR_0`\$) | Deflated Sharpe Ratio (DSR) | Passes 95% Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Best EMA Trend Config `(6, 240, 0.6)` | `36` | `-0.000691` | `0.014875` | `0.000562` | `False` |
| Best Random-Noise Signal (False-Discovery Check) | `100` | `-0.027145` | `0.025089` | `0.000001` | `False` |