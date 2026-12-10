# High-Throughput Statistical Backtesting & Overfitting Validation Suite

A quantitative research and validation engine combining **ArcticDB / Polars** columnar storage, a compiled **C++17 (`pybind11`)** sequential execution simulator, **Combinatorial Purged Cross-Validation (CPCV)**, and **Deflated Sharpe Ratio (DSR)** multiple-testing guards.

## Key Capabilities

* **Compiled C++17 Execution Simulator:** Models path-dependent turnover, transaction fees, and dynamic volatility-adjusted slippage ($\text{Cost}_t = |\Delta w_t|(c_{\text{fee}} + c_{\text{slip}}\hat{\sigma}_t)$) via `pybind11` with zero Python loop overhead.
* **Columnar Data & Lazy Feature Pipeline:** Uses **ArcticDB (LMDB)** / Parquet storage and **Polars** `LazyFrame` expressions for vectorized log-returns, realized volatility, and volatility-targeted position sizing.
* **Combinatorial Purged Cross-Validation (CPCV):** Evaluates all $\binom{N}{k}$ combinatorial train/test paths while applying forward label-horizon **purging** and post-test **embargo** buffers to eliminate temporal leakage.
* **Deflated Sharpe Ratio (DSR):** Corrects observed Sharpe ratios for return skewness ($\hat{\gamma}_3$), kurtosis ($\hat{\gamma}_4$), and selection bias across $M$ tested strategy configurations.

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

Verified on Windows (`x86_64`, Python `3.14.6`, MSVC C++17 `/O2`):

* **Unit Tests (`pytest -v`):** **4/4 passed** (`test_cpcv_split_count_and_zero_leakage`, `test_cpp_matches_python_reference`, `test_expected_max_sharpe_increases_with_trials`, `test_dsr_penalizes_spurious_selection`).

### 1,000,000-Bar Execution Throughput (`python -m benchmarks.bench_cpp_vs_py`)

Median of 5 runs across $1{,}000{,}000$ bars:

| Engine | Median Latency | Throughput | Speedup |
| :--- | ---: | ---: | ---: |
| Pure Python Loop | 452.85 ms | 2,208,250 bars/sec | 1.0x |
| C++17 `pybind11` Core (`_sim_engine`) | 6.58 ms | 152,056,565 bars/sec | **68.9x** |

### End-to-End CPCV & DSR Validation (`python -m src.runner`)

```text
=== High-Throughput CPCV & DSR Validation Summary ===
Execution Engine: C++17 pybind11 (_sim_engine)
Storage Backend: polars_parquet
CPCV Configuration: N=6, k=2 (15 splits)
Best Trend Strategy Params (fast, slow, vol_target): (6, 240, 0.6)
Best Strategy DSR Metrics: {'observed_sharpe_per_bar': -0.000691, 'annualized_sharpe': -0.0647, 'expected_max_null_sharpe': 0.014875, 'skewness': -0.0333, 'kurtosis': 3.5485, 'deflated_sharpe_ratio': 0.000562, 'passes_95_confidence': False}

False-Discovery Check (Best of 100 Random Noise Strategies):
Noise Strategy DSR Metrics: {'observed_sharpe_per_bar': -0.027145, 'annualized_sharpe': -2.5407, 'expected_max_null_sharpe': 0.025089, 'skewness': 0.0302, 'kurtosis': 6.3362, 'deflated_sharpe_ratio': 1e-06, 'passes_95_confidence': False}
```
