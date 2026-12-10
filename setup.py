import sys
from setuptools import find_packages, setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

extra_compile_args = ["/O2", "/std:c++17"] if sys.platform == "win32" else ["-O3", "-std=c++17"]

ext_modules = [
    Pybind11Extension(
        "_sim_engine",
        ["cpp/sim_engine.cpp"],
        extra_compile_args=extra_compile_args,
    ),
]

setup(
    name="quant-cpcv-backtest-engine",
    version="1.0.0",
    description="High-Throughput C++17 / Polars / ArcticDB Backtesting & CPCV/DSR Validation Engine",
    packages=find_packages(include=["src", "src.*"]),
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
