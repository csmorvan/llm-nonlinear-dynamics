import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_stats_by_prompt_temp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group by (prompt, temperature) and compute mean/std/count of frac_desirable.
    """
    df_clean = df.dropna(subset=["prompt", "temperature", "frac_desirable"])

    stats = (
        df_clean
        .groupby(["prompt", "temperature"])["frac_desirable"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    stats.rename(
        columns={
            "mean": "mean_frac_desirable",
            "std": "std_frac_desirable",
            "count": "num_runs",
        },
        inplace=True,
    )
    return stats


def compute_best_and_worst_temps(stats: pd.DataFrame) -> pd.DataFrame:
    """
    For each prompt, find the temperature with max and min mean_frac_desirable.
    """
    rows = []
    for prompt, sub in stats.groupby("prompt"):
        # best (max mean desirability)
        best_idx = sub["mean_frac_desirable"].idxmax()
        best = sub.loc[best_idx]

        # worst (min mean desirability)
        worst_idx = sub["mean_frac_desirable"].idxmin()
        worst = sub.loc[worst_idx]

        rows.append(
            {
                "prompt": prompt,
                "best_temperature": best["temperature"],
                "best_mean_frac_desirable": best["mean_frac_desirable"],
                "worst_temperature": worst["temperature"],
                "worst_mean_frac_desirable": worst["mean_frac_desirable"],
                "num_runs_used": int(sub["num_runs"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("prompt")


def compute_temperature_trends(stats: pd.DataFrame) -> pd.DataFrame:
    """
    For each prompt, fit a simple line:
        mean_frac_desirable ≈ slope * temperature + intercept
    using np.polyfit.
    """
    trend_rows = []
    for prompt, sub in stats.groupby("prompt"):
        x = sub["temperature"].values.astype(float)
        y = sub["mean_frac_desirable"].values.astype(float)

        if len(x) < 2:
            slope = np.nan
            intercept = np.nan
        else:
            slope, intercept = np.polyfit(x, y, 1)

        trend_rows.append(
            {
                "prompt": prompt,
                "slope_temp_to_frac_desirable": slope,
                "intercept": intercept,
                "num_temperatures": len(x),
            }
        )

    return pd.DataFrame(trend_rows).sort_values("prompt")


def make_temperature_curve_figure(stats: pd.DataFrame, out_path: str) -> None:
    """
    Line plot: temperature vs mean_frac_desirable for each prompt.
    (This is similar to your old fig1 but now guaranteed to use all temps.)
    """
    plt.figure(figsize=(6, 4))

    for prompt, sub in stats.groupby("prompt"):
        sub_sorted = sub.sort_values("temperature")
        plt.plot(
            sub_sorted["temperature"],
            sub_sorted["mean_frac_desirable"],
            marker="o",
            label=prompt,
        )

    plt.xlabel("Temperature")
    plt.ylabel("Mean fraction desirable")
    plt.title("Mean desirable fraction vs. sampling temperature")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def write_temperature_interpretation(
    stats: pd.DataFrame,
    best_worst: pd.DataFrame,
    trends: pd.DataFrame,
    out_path: str,
) -> None:
    """
    Write a markdown file summarizing what temperature seems best for each prompt.
    """
    lines = []
    lines.append("# Temperature effects on desirability\n")

    # Global overview
    overall_mean = stats["mean_frac_desirable"].mean()
    overall_minT = stats["temperature"].min()
    overall_maxT = stats["temperature"].max()
    lines.append(
        f"- Across all prompts and temperatures, the **average mean fraction "
        f"desirable** was **{overall_mean:.3f}** over the range "
        f"**T ∈ [{overall_minT:.3f}, {overall_maxT:.3f}]**.\n"
    )

    # Per-prompt best & worst temperatures
    lines.append("## Best and worst temperatures per prompt\n")
    for _, row in best_worst.iterrows():
        prompt = row["prompt"]
        bt = row["best_temperature"]
        bw = row["worst_temperature"]
        bf = row["best_mean_frac_desirable"]
        wf = row["worst_mean_frac_desirable"]

        lines.append(
            f"- **{prompt}**: best mean desirability at **T = {bt:.3f}** "
            f"(mean frac_desirable = {bf:.3f}); worst at **T = {bw:.3f}** "
            f"(mean frac_desirable = {wf:.3f})."
        )
    lines.append("")

    # Trend description
    lines.append("## Temperature–desirability trends\n")
    lines.append(
        "The table below summarizes whether increasing temperature tends to "
        "help or hurt desirability for each prompt (based on a simple linear fit)."
    )
    lines.append("")
    for _, row in trends.iterrows():
        prompt = row["prompt"]
        slope = row["slope_temp_to_frac_desirable"]
        if np.isnan(slope):
            desc = "not enough temperatures to estimate a trend."
        elif slope > 0:
            desc = (
                f"higher temperatures **increase** desirability on average "
                f"(slope ≈ {slope:.3f})."
            )
        elif slope < 0:
            desc = (
                f"higher temperatures **decrease** desirability on average "
                f"(slope ≈ {slope:.3f})."
            )
        else:
            desc = "no clear linear trend (slope ≈ 0)."

        lines.append(f"- **{prompt}**: {desc}")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary_csv",
        type=str,
        default="all_runs_summary.csv",
        help="CSV produced by summarize_all_runs.py",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="analysis_output",
        help="Directory for new analysis outputs.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load summary CSV
    # ------------------------------------------------------------------
    df = pd.read_csv(args.summary_csv)

    # ------------------------------------------------------------------
    # 1) Per-prompt × temperature stats
    # ------------------------------------------------------------------
    stats = compute_stats_by_prompt_temp(df)
    stats_path = os.path.join(args.out_dir, "stats_by_prompt_temp_full.csv")
    stats.to_csv(stats_path, index=False)
    print(f"[INFO] Saved per-prompt×temperature stats → {stats_path}")

    # ------------------------------------------------------------------
    # 2) Best & worst temperatures per prompt
    # ------------------------------------------------------------------
    best_worst = compute_best_and_worst_temps(stats)
    best_path = os.path.join(args.out_dir, "best_temperature_per_prompt.csv")
    best_worst.to_csv(best_path, index=False)
    print(f"[INFO] Saved best/worst temperature per prompt → {best_path}")

    # ------------------------------------------------------------------
    # 3) Simple linear trends temperature → desirability
    # ------------------------------------------------------------------
    trends = compute_temperature_trends(stats)
    trends_path = os.path.join(args.out_dir, "temperature_trends_by_prompt.csv")
    trends.to_csv(trends_path, index=False)
    print(f"[INFO] Saved temperature trends per prompt → {trends_path}")

    # ------------------------------------------------------------------
    # 4) New figure: temperature curves with all temps
    # ------------------------------------------------------------------
    fig_path = os.path.join(args.out_dir, "fig_temp_vs_frac_desirable_curves.png")
    make_temperature_curve_figure(stats, fig_path)
    print(f"[INFO] Saved temperature curve figure → {fig_path}")

    # ------------------------------------------------------------------
    # 5) New interpretation markdown focused on temperature effects
    # ------------------------------------------------------------------
    interp_path = os.path.join(
        args.out_dir, "interpretation_temperature_effects.md"
    )
    write_temperature_interpretation(stats, best_worst, trends, interp_path)
    print(f"[INFO] Wrote temperature interpretation → {interp_path}")


if __name__ == "__main__":
    main()
