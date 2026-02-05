"""Experiments module for benchmarks and ablation studies."""

from .synthetic_benchmark import SyntheticBenchmark
from .comparison import run_comparison
from .ablation import run_ablation_study

__all__ = ['SyntheticBenchmark', 'run_comparison', 'run_ablation_study']
