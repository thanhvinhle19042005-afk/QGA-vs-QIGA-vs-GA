"""Statistical reporting and publication-quality plotting utilities."""

from .plots import (
    plot_ablation,
    plot_convergence_curves,
    plot_double_advantage,
    plot_scaling_curve,
)
from .stats import compute_summary_statistics, export_statistics

__all__ = [
    "compute_summary_statistics",
    "export_statistics",
    "plot_convergence_curves",
    "plot_double_advantage",
    "plot_scaling_curve",
    "plot_ablation",
]
