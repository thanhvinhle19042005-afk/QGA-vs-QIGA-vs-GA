"""Statistical summaries, Wilcoxon rank-sum tests, and CSV/LaTeX table export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ranksums


def _escape_latex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _fmt_num(val: float) -> str:
    if not np.isfinite(val):
        return "--"
    abs_v = abs(val)
    if abs_v == 0.0:
        return "0.00"
    if abs_v < 1e-2 or abs_v >= 1e4:
        return f"{val:.2e}"
    return f"{val:.3f}"


def compute_summary_statistics(
    df: pd.DataFrame,
    reference_algorithm: str = "APIQIGA",
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-(problem, algorithm) stats and pairwise Wilcoxon rank-sum tests."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    summary_rows: list[dict] = []
    wilcoxon_rows: list[dict] = []

    problems = list(dict.fromkeys(df["problem"].tolist()))
    algorithms = list(dict.fromkeys(df["algorithm"].tolist()))

    for prob in problems:
        sub_p = df[df["problem"] == prob]
        dim = int(sub_p["dim"].iloc[0])
        ref_sub = sub_p[sub_p["algorithm"] == reference_algorithm]
        ref_vals = ref_sub["best_fitness"].to_numpy(dtype=np.float64)

        for alg in algorithms:
            sub = sub_p[sub_p["algorithm"] == alg]
            if sub.empty:
                continue

            fits = sub["best_fitness"].to_numpy(dtype=np.float64)
            errs = sub["optimality_error"].to_numpy(dtype=np.float64)
            times = sub["wall_time_sec"].to_numpy(dtype=np.float64)
            rams = sub["peak_memory_mb"].to_numpy(dtype=np.float64)

            nfe_targets = sub["nfe_to_target"].dropna().to_numpy(dtype=np.float64)
            mean_nfe_target = float(np.mean(nfe_targets)) if nfe_targets.size > 0 else np.nan
            hit_rate = float(nfe_targets.size) / float(len(sub))

            mean_f = float(np.mean(fits))
            std_f = float(np.std(fits, ddof=1)) if len(fits) > 1 else 0.0
            med_f = float(np.median(fits))
            q75, q25 = np.percentile(fits, [75, 25])
            iqr_f = float(q75 - q25)
            best_f = float(np.min(fits))

            mean_err = float(np.mean(errs))
            std_err = float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0

            # Pairwise two-sided Wilcoxon rank-sum test: reference_algorithm vs alg
            if alg == reference_algorithm:
                p_val = np.nan
                stat_val = np.nan
                symbol = "Ref"
            elif ref_vals.size > 0 and fits.size > 0:
                if np.allclose(ref_vals, fits) and ref_vals.size == fits.size:
                    stat_val, p_val = 0.0, 1.0
                else:
                    res = ranksums(ref_vals, fits, alternative="two-sided")
                    stat_val, p_val = float(res[0]), float(res[1])
                if np.isfinite(p_val) and p_val < alpha:
                    ref_med = float(np.median(ref_vals))
                    alg_med = med_f
                    if ref_med < alg_med or (np.isclose(ref_med, alg_med) and float(np.mean(ref_vals)) < mean_f):
                        symbol = "+"
                    else:
                        symbol = "-"
                else:
                    symbol = "="

                wilcoxon_rows.append(
                    {
                        "problem": prob,
                        "dim": dim,
                        "reference": reference_algorithm,
                        "baseline": alg,
                        "statistic": stat_val,
                        "p_value": p_val,
                        "alpha": alpha,
                        "result": symbol,
                    }
                )
            else:
                p_val = np.nan
                stat_val = np.nan
                symbol = "="

            summary_rows.append(
                {
                    "problem": prob,
                    "dim": dim,
                    "algorithm": alg,
                    "n_runs": int(len(sub)),
                    "mean_fitness": mean_f,
                    "std_fitness": std_f,
                    "mean_std": f"{_fmt_num(mean_f)} ± {_fmt_num(std_f)}",
                    "median_fitness": med_f,
                    "iqr_fitness": iqr_f,
                    "median_iqr": f"{_fmt_num(med_f)} ({_fmt_num(iqr_f)})",
                    "best_fitness": best_f,
                    "mean_error": mean_err,
                    "std_error": std_err,
                    "mean_nfe_to_target": mean_nfe_target,
                    "target_hit_rate": hit_rate,
                    "mean_wall_time_sec": float(np.mean(times)),
                    "mean_peak_memory_mb": float(np.mean(rams)),
                    "wilcoxon_p": p_val,
                    "wilcoxon_symbol": symbol,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    wilcoxon_df = pd.DataFrame(wilcoxon_rows)
    return summary_df, wilcoxon_df


def build_latex_table(
    summary_df: pd.DataFrame,
    wilcoxon_df: pd.DataFrame,
    caption: str = "Empirical Benchmark Results",
    label: str = "tab:benchmark_results",
    reference_algorithm: str = "APIQIGA",
) -> str:
    """Format summary statistics and Wilcoxon win/tie/loss counts as a publication LaTeX table."""
    lines: list[str] = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\small",
        f"\\caption{{{_escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Problem & Algorithm & Mean $\pm$ Std & Median (IQR) & Best & Mean NFE & Time (s) & RAM (MB) \\",
        r"\midrule",
    ]

    problems = list(dict.fromkeys(summary_df["problem"].tolist()))
    for p_idx, prob in enumerate(problems):
        sub = summary_df[summary_df["problem"] == prob]
        best_mean = float(sub["mean_fitness"].min())
        for row_idx, (_, row) in enumerate(sub.iterrows()):
            prob_col = _escape_latex(prob) if row_idx == 0 else ""
            alg_col = _escape_latex(row["algorithm"])

            mean_f_val = float(row["mean_fitness"])
            std_f_val = float(row["std_fitness"])
            med_f_val = float(row["median_fitness"])
            iqr_f_val = float(row["iqr_fitness"])
            best_f_val = float(row["best_fitness"])

            mean_str = f"{_fmt_num(mean_f_val)} $\\pm$ {_fmt_num(std_f_val)}"
            if np.isclose(mean_f_val, best_mean, rtol=1e-9, atol=1e-12):
                mean_str = f"\\textbf{{{mean_str}}}"

            sym = row["wilcoxon_symbol"]
            if sym in ("+", "=", "-"):
                mean_str = f"{mean_str} $^{{{sym}}}$"

            med_str = f"{_fmt_num(med_f_val)} ({_fmt_num(iqr_f_val)})"
            best_str = _fmt_num(best_f_val)
            nfe_str = (
                f"{float(row['mean_nfe_to_target']):.1f}"
                if bool(pd.notna(row["mean_nfe_to_target"]))
                else "--"
            )
            time_str = f"{float(row['mean_wall_time_sec']):.3f}"
            ram_str = f"{float(row['mean_peak_memory_mb']):.2f}"

            lines.append(
                f"{prob_col} & {alg_col} & {mean_str} & {med_str} & {best_str} & {nfe_str} & {time_str} & {ram_str} \\\\"
            )
        if p_idx < len(problems) - 1:
            lines.append(r"\midrule")

    # Win / Tie / Loss summary footer
    wtl_parts: list[str] = []
    if not wilcoxon_df.empty:
        for base in dict.fromkeys(wilcoxon_df["baseline"].tolist()):
            sub_w = wilcoxon_df[wilcoxon_df["baseline"] == base]
            wins = int((sub_w["result"] == "+").sum())
            ties = int((sub_w["result"] == "=").sum())
            losses = int((sub_w["result"] == "-").sum())
            wtl_parts.append(f"vs. {_escape_latex(base)}: {wins}/{ties}/{losses}")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if wtl_parts:
        wtl_note = "; ".join(wtl_parts)
        lines.append(
            f"\\vspace{{2pt}}\\\\\\footnotesize{{Wilcoxon rank-sum ($\\alpha=0.05$, "
            f"{_escape_latex(reference_algorithm)} $+/=/-$): {wtl_note}.}}"
        )
    lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def export_statistics(
    df: pd.DataFrame,
    output_dir: str | Path,
    reference_algorithm: str = "APIQIGA",
    alpha: float = 0.05,
    prefix: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute and export CSV and LaTeX statistical tables into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_df, wilcoxon_df = compute_summary_statistics(
        df=df, reference_algorithm=reference_algorithm, alpha=alpha
    )
    tag = f"{prefix}_" if prefix else ""
    summary_df.to_csv(out / f"{tag}summary_stats.csv", index=False)
    wilcoxon_df.to_csv(out / f"{tag}wilcoxon_tests.csv", index=False)

    tex = build_latex_table(
        summary_df=summary_df,
        wilcoxon_df=wilcoxon_df,
        caption=f"Benchmark Summary ({prefix or 'All Problems'})",
        label=f"tab:{tag}benchmark_summary",
        reference_algorithm=reference_algorithm,
    )
    (out / f"{tag}summary_table.tex").write_text(tex, encoding="utf-8")
    return summary_df, wilcoxon_df
