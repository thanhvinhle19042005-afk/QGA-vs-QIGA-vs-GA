"""Publication-quality 300 DPI PNG + PDF plotting suite for the Two-Tier Benchmark."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import t as student_t

# Publication-ready styling (colorblind-friendly palette)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    }
)

ALG_PALETTE: dict[str, str] = {
    "CGA": "#EAB308",
    "IslandCGA": "#55A868",
    "StandardQIGA": "#DD8452",
    "GeneralHQGA_ideal": "#C44E52",
    "GeneralHQGA_noisy": "#8172B3",
    "APIQIGA": "#0072B2",
    "API-QIGA (Full)": "#0072B2",
    "w/o Adaptive Interference": "#E69F00",
    "w/o Phase-Distance Partner": "#009E73",
    "w/o Dynamic Rotation": "#CC79A7",
    "w/o Anti-Stagnation Reset": "#D55E00",
}

ALG_MARKERS: dict[str, str] = {
    "CGA": "o",
    "IslandCGA": "s",
    "StandardQIGA": "^",
    "GeneralHQGA_ideal": "D",
    "GeneralHQGA_noisy": "v",
    "APIQIGA": "*",
}


def _color_for(alg: str, fallback_idx: int = 0) -> str:
    if alg in ALG_PALETTE:
        return ALG_PALETTE[alg]
    fallback = sns.color_palette("colorblind", 10)
    return mcolors.to_hex(fallback[fallback_idx % len(fallback)])


def _save_fig(fig: Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _mean_and_ci95(matrix: np.ndarray, log_space: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute column-wise mean and 95% CI (lower, upper); uses log-space band for log axes."""
    n = matrix.shape[0]
    if n <= 1:
        mean = np.mean(matrix, axis=0)
        return mean, mean.copy(), mean.copy()

    # Cap t-critical for tiny smoke-test sample sizes (df=1 has t=12.7) while keeping exact t for n>=5
    t_crit = float(student_t.ppf(0.975, df=n - 1)) if n >= 5 else 1.96

    if log_space:
        safe = np.maximum(matrix, 1e-12)
        log_m = np.log10(safe)
        mean_l = np.mean(log_m, axis=0)
        se_l = np.std(log_m, axis=0, ddof=1) / math.sqrt(n)
        mean = np.mean(safe, axis=0)
        lower = np.power(10.0, mean_l - t_crit * se_l)
        upper = np.power(10.0, mean_l + t_crit * se_l)
        return mean, np.minimum(lower, mean), np.maximum(upper, mean)

    mean = np.mean(matrix, axis=0)
    se = np.std(matrix, axis=0, ddof=1) / math.sqrt(n)
    return mean, mean - t_crit * se, mean + t_crit * se


def plot_convergence_curves(
    histories: list[dict[str, Any]],
    output_dir: str | Path,
) -> list[Path]:
    """Plot Mean Best Fitness +/- 95% CI vs. NFE per problem and as a combined grid."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not histories:
        return []

    problems = list(dict.fromkeys(h["problem"] for h in histories))
    all_algs = list(dict.fromkeys(h["algorithm"] for h in histories))
    saved: list[Path] = []

    n_probs = len(problems)
    ncols = min(3, n_probs)
    nrows = math.ceil(n_probs / ncols)
    grid_fig, grid_axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows), squeeze=False
    )

    for p_idx, prob in enumerate(problems):
        sub_h = [h for h in histories if h["problem"] == prob]
        ptype = sub_h[0].get("problem_type", "continuous")
        is_continuous = ptype in ("sphere", "rastrigin", "salomon")
        is_knapsack = ptype == "knapsack"
        algs = list(dict.fromkeys(h["algorithm"] for h in sub_h))

        ind_fig, ind_ax = plt.subplots(figsize=(6.0, 4.2))
        grid_ax = grid_axes[p_idx // ncols][p_idx % ncols]

        for ax in (ind_ax, grid_ax):
            for alg in algs:
                a_idx = all_algs.index(alg)
                runs = [h for h in sub_h if h["algorithm"] == alg]
                nfe_x = np.asarray(runs[0]["nfe_history"], dtype=np.float64)
                mat = np.asarray([r["convergence_history"] for r in runs], dtype=np.float64)

                if is_knapsack:
                    mat = -mat
                elif is_continuous:
                    mat = np.maximum(mat, 1e-12)

                mean, lower, upper = _mean_and_ci95(mat, log_space=is_continuous)
                color = _color_for(alg, a_idx)
                lw = 2.4 if alg == "APIQIGA" else 1.7
                zorder = 5 if alg == "APIQIGA" else 3
                ax.plot(nfe_x, mean, label=alg, color=color, linewidth=lw, zorder=zorder)
                ax.fill_between(nfe_x, lower, upper, color=color, alpha=0.18, zorder=zorder - 1)

            known_raw = sub_h[0].get("known_raw_optimum")
            if known_raw is not None and not is_continuous:
                ax.axhline(
                    float(known_raw),
                    color="#222222",
                    linestyle="--",
                    linewidth=1.1,
                    label=f"Exact Opt ({float(known_raw):.1f})",
                )

            if is_continuous:
                ax.set_yscale("log")
                ax.set_ylabel("Best Fitness (log scale)")
            elif is_knapsack:
                ax.set_ylabel("Total Value (higher is better)")
            else:
                ax.set_ylabel("Best Tour Length")

            ax.set_xlabel("Number of Function Evaluations (NFE)")
            ax.set_title(prob)
            ax.grid(True, which="both", linestyle=":", alpha=0.5)

        ind_ax.legend(loc="best", fontsize=8.5)
        ind_base = out / f"convergence_{prob}"
        _save_fig(ind_fig, ind_base)
        saved.append(ind_base.with_suffix(".png"))

    for empty_idx in range(n_probs, nrows * ncols):
        grid_axes[empty_idx // ncols][empty_idx % ncols].set_visible(False)

    # Shared figure-level legend covering every algorithm in the benchmark
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=_color_for(alg, idx),
            lw=2.4 if alg == "APIQIGA" else 1.8,
            label=alg,
        )
        for idx, alg in enumerate(all_algs)
    ]
    legend_handles.append(
        Line2D([0], [0], color="#222222", lw=1.2, linestyle="--", label="Exact Optimum")
    )
    grid_fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(len(legend_handles), 4),
        fontsize=9.0,
    )
    grid_fig.suptitle("Convergence Curves (Mean ± 95% CI vs. NFE)", y=1.08, fontsize=13)
    grid_fig.tight_layout()
    grid_base = out / "convergence_curves"
    _save_fig(grid_fig, grid_base)
    saved.append(grid_base.with_suffix(".png"))
    return saved


def _modified_z_mask(values: np.ndarray, threshold: float = 3.5) -> np.ndarray:
    """Boolean mask keeping inliers under the median-modified Z-score |M_i| <= threshold."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 3:
        return np.ones(arr.shape, dtype=bool)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad <= 1e-12:
        return np.ones(arr.shape, dtype=bool)
    mod_z = 0.6745 * (arr - med) / mad
    return np.abs(mod_z) <= threshold


def _draw_confidence_ellipse(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    n_std: float,
    color: str,
    linestyle: str = "-",
    alpha: float = 0.85,
) -> None:
    """Draw a pure-NumPy Gaussian covariance ellipse (1-sigma / 2-sigma) on ax."""
    if x.size < 2:
        return
    pts = np.vstack([x, y])
    mean = np.mean(pts, axis=1)
    cov = np.cov(pts)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return

    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    width = 2.0 * n_std * math.sqrt(float(eigvals[0]))
    height = 2.0 * n_std * math.sqrt(float(eigvals[1]))
    if width <= 1e-4 and height <= 1e-4:
        return

    ell = mpatches.Ellipse(
        xy=(float(mean[0]), float(mean[1])),
        width=max(width, 1.0),
        height=max(height, 1.0),
        angle=angle,
        edgecolor=color,
        facecolor="none",
        linewidth=1.5 if n_std <= 1.1 else 1.0,
        linestyle=linestyle,
        alpha=alpha,
    )
    ax.add_patch(ell)


def _draw_styled_boxplot(
    ax: Axes,
    data_list: list[np.ndarray],
    positions: list[float],
    colors: list[str],
    widths: float = 0.52,
) -> dict[str, Any]:
    """Native Matplotlib 3.11+ warning-free styled vertical boxplot."""
    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=widths,
        patch_artist=True,
        orientation="vertical",
        showfliers=True,
        flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.65, "markeredgecolor": "#444444"},
        medianprops={"color": "#111111", "linewidth": 1.4},
        whiskerprops={"color": "#444444", "linewidth": 1.1},
        capprops={"color": "#444444", "linewidth": 1.1},
    )
    for box, color in zip(bp["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.78)
        box.set_edgecolor("#222222")
        box.set_linewidth(0.9)
    return bp


def plot_double_advantage(
    df: pd.DataFrame,
    output_dir: str | Path,
    baseline: str = "CGA",
    clip_y: tuple[float, float] = (-150.0, 150.0),
) -> Path | None:
    """Generate the Double Advantage Plot (Lima et al., 2026 style) with Quadrant I zoom & boxplots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if df.empty or baseline not in set(df["algorithm"]):
        return None

    base_df = df[df["algorithm"] == baseline].set_index(["problem", "seed"])
    rows: list[dict[str, Any]] = []

    for _, row in df[df["algorithm"] != baseline].iterrows():
        key = (row["problem"], row["seed"])
        if key not in base_df.index:
            continue
        b = base_df.loc[key]
        if isinstance(b, pd.DataFrame):
            b = b.iloc[0]

        nfe_base = float(b["nfe_to_target"]) if pd.notna(b["nfe_to_target"]) else float(b["total_nfe"])
        nfe_alg = float(row["nfe_to_target"]) if pd.notna(row["nfe_to_target"]) else float(row["total_nfe"])
        speedup = ((nfe_base - nfe_alg) / max(nfe_base, 1e-12)) * 100.0

        err_base = float(b["optimality_error"])
        err_alg = float(row["optimality_error"])
        accuracy = ((err_base - err_alg) / (abs(err_base) + 1e-12)) * 100.0

        rows.append(
            {
                "problem": row["problem"],
                "seed": int(row["seed"]),
                "algorithm": row["algorithm"],
                "speedup_pct": float(speedup),
                "accuracy_pct": float(accuracy),
                "accuracy_clipped": float(np.clip(accuracy, clip_y[0], clip_y[1])),
            }
        )

    adv_df = pd.DataFrame(rows)
    if adv_df.empty:
        return None

    adv_df.to_csv(out / "double_advantage_data.csv", index=False)

    fig = plt.figure(figsize=(16.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.12], wspace=0.28)
    ax_main = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])
    ax_box = fig.add_subplot(gs[0, 2])

    algs = list(dict.fromkeys(adv_df["algorithm"].tolist()))
    inlier_x_all: list[float] = [0.0]

    per_alg_inliers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for alg in algs:
        sub = adv_df[adv_df["algorithm"] == alg]
        x_vals = sub["speedup_pct"].to_numpy(dtype=np.float64)
        y_vals = sub["accuracy_clipped"].to_numpy(dtype=np.float64)
        mask = _modified_z_mask(x_vals, threshold=3.5)
        per_alg_inliers[alg] = (x_vals[mask], y_vals[mask])
        inlier_x_all.extend(x_vals[mask].tolist())

    x_min_all = min(-30.0, float(np.min(inlier_x_all)) - 12.0)
    x_max_all = max(105.0, float(np.max(inlier_x_all)) + 12.0)
    y_min_all = min(clip_y[0] - 10.0, -160.0)
    y_max_all = max(clip_y[1] + 10.0, 160.0)

    # Shade Quadrant I (Double Advantage region)
    q1_rect = mpatches.Rectangle(
        (0.0, 0.0),
        x_max_all,
        y_max_all,
        facecolor="#E6F4EA",
        edgecolor="none",
        alpha=0.65,
        zorder=0,
    )
    ax_main.add_patch(q1_rect)
    ax_main.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax_main.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax_main.scatter(
        [0.0],
        [0.0],
        color="#111111",
        marker="*",
        s=170,
        zorder=6,
        label=f"{baseline} Baseline (0%, 0%)",
    )

    for a_idx, alg in enumerate(algs):
        x_in, y_in = per_alg_inliers[alg]
        color = _color_for(alg, a_idx)
        marker = ALG_MARKERS.get(alg, "o")

        ax_main.scatter(
            x_in,
            y_in,
            color=color,
            marker=marker,
            s=44,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.4,
            label=alg,
            zorder=4,
        )
        _draw_confidence_ellipse(ax_main, x_in, y_in, n_std=1.0, color=color, linestyle="-")
        _draw_confidence_ellipse(ax_main, x_in, y_in, n_std=2.0, color=color, linestyle=":")

        q1_mask = (x_in >= 0.0) & (y_in >= 0.0)
        if np.any(q1_mask):
            ax_zoom.scatter(
                x_in[q1_mask],
                y_in[q1_mask],
                color=color,
                marker=marker,
                s=52,
                alpha=0.82,
                edgecolors="white",
                linewidths=0.5,
                label=alg,
                zorder=4,
            )
            _draw_confidence_ellipse(
                ax_zoom, x_in[q1_mask], y_in[q1_mask], n_std=1.0, color=color, linestyle="-"
            )

    ax_main.text(
        0.97,
        0.96,
        "Quadrant I:\nDouble Advantage",
        transform=ax_main.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#1E6F3D",
    )
    ax_main.set_xlim(x_min_all, x_max_all)
    ax_main.set_ylim(y_min_all, y_max_all)
    ax_main.set_xlabel("Speedup Advantage vs. CGA (%)")
    ax_main.set_ylabel("Accuracy Advantage vs. CGA (%) [clipped]")
    ax_main.set_title("(a) Double Advantage Space (1σ / 2σ Ellipses)")
    ax_main.legend(loc="lower left", fontsize=7.8)

    # Panel B: Zoomed Quadrant I
    ax_zoom.set_facecolor("#F4FBF6")
    ax_zoom.set_xlim(-2.0, max(20.0, x_max_all))
    ax_zoom.set_ylim(-2.0, max(20.0, y_max_all))
    ax_zoom.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--")
    ax_zoom.axvline(0.0, color="#444444", linewidth=0.9, linestyle="--")
    ax_zoom.set_xlabel("Speedup Advantage (%)")
    ax_zoom.set_ylabel("Accuracy Advantage (%)")
    ax_zoom.set_title("(b) Zoomed Quadrant I (Speedup ≥ 0, Accuracy ≥ 0)")

    # Panel C: Full-data (unclipped) companion boxplots on symlog y-axis
    box_data: list[np.ndarray] = []
    box_pos: list[float] = []
    box_colors: list[str] = []
    tick_pos: list[float] = []

    for idx, alg in enumerate(algs):
        sub = adv_df[adv_df["algorithm"] == alg]
        center = float(idx) * 2.2
        tick_pos.append(center)
        box_data.append(sub["speedup_pct"].to_numpy(dtype=np.float64))
        box_pos.append(center - 0.36)
        box_colors.append("#4C72B0")
        box_data.append(sub["accuracy_pct"].to_numpy(dtype=np.float64))
        box_pos.append(center + 0.36)
        box_colors.append("#009E73")

    _draw_styled_boxplot(ax_box, box_data, box_pos, box_colors, widths=0.62)
    ax_box.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--")
    ax_box.set_yscale("symlog", linthresh=50.0)
    ax_box.set_xticks(tick_pos)
    ax_box.set_xticklabels(algs, rotation=28, ha="right", fontsize=8.5)
    ax_box.set_ylabel("Full-Data Advantage (%, symlog)")
    ax_box.set_title("(c) Unclipped Advantage Distributions")
    ax_box.legend(
        handles=[
            mpatches.Patch(facecolor="#4C72B0", edgecolor="#222222", alpha=0.78, label="Speedup (%)"),
            mpatches.Patch(facecolor="#009E73", edgecolor="#222222", alpha=0.78, label="Accuracy (%)"),
        ],
        loc="best",
        fontsize=8.0,
    )

    out_base = out / "double_advantage"
    _save_fig(fig, out_base)
    return out_base.with_suffix(".png")


def plot_scaling_curve(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> Path | None:
    """Plot log-scale Wall-Clock Time and Peak RAM vs. Problem Dimension / Qubit Count."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return None

    fig, (ax_time, ax_ram) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    algs = list(dict.fromkeys(df["algorithm"].tolist()))

    for a_idx, alg in enumerate(algs):
        sub = df[df["algorithm"] == alg]
        grouped = (
            sub.groupby("dim", as_index=False)
            .agg(
                time_mean=("wall_time_sec", "mean"),
                time_std=("wall_time_sec", "std"),
                ram_mean=("peak_memory_mb", "mean"),
                ram_std=("peak_memory_mb", "std"),
            )
            .sort_values("dim")
        )
        dims = grouped["dim"].to_numpy(dtype=np.float64)
        t_mean = np.maximum(grouped["time_mean"].to_numpy(dtype=np.float64), 1e-5)
        t_std = np.nan_to_num(grouped["time_std"].to_numpy(dtype=np.float64), nan=0.0)
        r_mean = np.maximum(grouped["ram_mean"].to_numpy(dtype=np.float64), 1e-3)
        r_std = np.nan_to_num(grouped["ram_std"].to_numpy(dtype=np.float64), nan=0.0)

        color = _color_for(alg, a_idx)
        marker = ALG_MARKERS.get(alg, "o")
        lw = 2.4 if alg == "APIQIGA" else 1.8

        ax_time.errorbar(
            dims,
            t_mean,
            yerr=np.minimum(t_std, 0.8 * t_mean),
            label=alg,
            color=color,
            marker=marker,
            linewidth=lw,
            capsize=3,
        )
        ax_ram.errorbar(
            dims,
            r_mean,
            yerr=np.minimum(r_std, 0.8 * r_mean),
            label=alg,
            color=color,
            marker=marker,
            linewidth=lw,
            capsize=3,
        )

    ax_time.set_yscale("log")
    ax_time.set_xlabel("Problem Dimension / Qubits (n)")
    ax_time.set_ylabel("Wall-Clock Runtime (s, log scale)")
    ax_time.set_title("(a) Runtime Scaling vs. Problem Dimension")
    ax_time.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_time.legend(loc="best", fontsize=8.5)

    ax_ram.set_yscale("log")
    ax_ram.set_xlabel("Problem Dimension / Qubits (n)")
    ax_ram.set_ylabel("Peak Memory Usage (MB, log scale)")
    ax_ram.set_title("(b) Memory Scaling vs. Problem Dimension")
    ax_ram.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_ram.legend(loc="best", fontsize=8.5)

    fig.suptitle("Computational Scaling: Gate-Based HQGA vs. Quantum-Inspired & Classical GAs", y=1.02)
    fig.tight_layout()

    out_base = out / "scaling_curve"
    _save_fig(fig, out_base)
    return out_base.with_suffix(".png")


def plot_ablation(
    ablation_df: pd.DataFrame,
    output_dir: str | Path,
) -> Path | None:
    """Plot box + mean comparison of the 5 API-QIGA ablation variants across benchmark problems."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if ablation_df.empty:
        return None

    problems = list(dict.fromkeys(ablation_df["problem"].tolist()))
    variants = list(dict.fromkeys(ablation_df["algorithm"].tolist()))
    n_probs = len(problems)
    ncols = min(3, n_probs)
    nrows = math.ceil(n_probs / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.3 * nrows), squeeze=False)
    colors = [_color_for(v, idx) for idx, v in enumerate(variants)]
    positions = [float(i) for i in range(len(variants))]

    for p_idx, prob in enumerate(problems):
        ax = axes[p_idx // ncols][p_idx % ncols]
        sub = ablation_df[ablation_df["problem"] == prob].copy()
        ptype = sub["problem_type"].iloc[0] if "problem_type" in sub.columns else ""
        is_knapsack = ptype == "knapsack"
        y_col = "best_raw_objective" if is_knapsack else "best_fitness"

        data_list = [sub[sub["algorithm"] == v][y_col].to_numpy(dtype=np.float64) for v in variants]
        _draw_styled_boxplot(ax, data_list, positions, colors, widths=0.56)

        means = [float(np.mean(vals)) for vals in data_list]
        ax.scatter(
            positions,
            means,
            color="#111111",
            marker="D",
            s=36,
            zorder=5,
            label="Mean",
        )
        ax.set_xticks(positions)
        ax.set_xticklabels(variants, rotation=28, ha="right", fontsize=8.5)
        ax.set_title(prob)
        ax.set_ylabel("Total Value (higher is better)" if is_knapsack else "Best Fitness (lower is better)")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    for empty_idx in range(n_probs, nrows * ncols):
        axes[empty_idx // ncols][empty_idx % ncols].set_visible(False)

    fig.suptitle("API-QIGA Component Ablation Study (Boxplots & Means)", y=1.02, fontsize=13)
    fig.tight_layout()

    out_base = out / "ablation_comparison"
    _save_fig(fig, out_base)
    return out_base.with_suffix(".png")
