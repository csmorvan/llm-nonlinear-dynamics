import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_out_dir(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)


def load_summary(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def figure_frac_desirable_by_prompt_temp(df, out_dir):
    """
    Figure 1 – fraction desirable vs temperature for each prompt.
    """
    fig, ax = plt.subplots()
    sub = df.dropna(subset=["temperature", "frac_desirable"])
    if sub.empty:
        print("[WARN] No temperature / frac_desirable data for figure 1")
        return None

    for prompt, g in sub.groupby("prompt"):
        g_sorted = g.sort_values("temperature")
        ax.plot(
            g_sorted["temperature"],
            g_sorted["frac_desirable"],
            marker="o",
            label=prompt,
        )

    ax.set_xlabel("Temperature")
    ax.set_ylabel("Fraction desirable")
    ax.set_title("Desirable fraction vs. sampling temperature")
    ax.legend()
    fig.tight_layout()

    fname = os.path.join(out_dir, "fig1_frac_desirable_by_prompt_temp.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

    caption = (
        "Figure 1. Fraction of desirable outputs as a function of sampling "
        "temperature for each prompt. Higher points indicate more runs "
        "classified as desirable at that temperature."
    )
    return fname, caption


def figure_ppl_stab_by_desirability(df, out_dir):
    """
    Figure 2 – boxplots of mean perplexity / stability for high- vs low-desirable runs.
    """
    sub = df.dropna(subset=["mean_perplexity", "mean_stability", "frac_desirable"])
    if sub.empty:
        print("[WARN] No data for figure 2")
        return None

    # Split runs into “high desirable” and “low desirable” by median
    threshold = sub["frac_desirable"].median()
    sub = sub.copy()
    sub["desirability_group"] = np.where(
        sub["frac_desirable"] >= threshold,
        "high-desirable runs",
        "low-desirable runs",
    )

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    # Perplexity boxplot
    groups = [g["mean_perplexity"].values for _, g in sub.groupby("desirability_group")]
    labels = [name for name, _ in sub.groupby("desirability_group")]
    axes[0].boxplot(groups, labels=labels)
    axes[0].set_ylabel("Mean perplexity")
    axes[0].set_title("Perplexity by run-level desirability")

    # Stability boxplot
    groups_s = [g["mean_stability"].values for _, g in sub.groupby("desirability_group")]
    axes[1].boxplot(groups_s, labels=labels)
    axes[1].set_ylabel("Mean stability")
    axes[1].set_title("Stability by run-level desirability")

    fig.tight_layout()

    fname = os.path.join(out_dir, "fig2_ppl_stab_by_desirability.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

    caption = (
        "Figure 2. Distribution of run-level mean perplexity and stability "
        "for runs with relatively high vs. low fractions of desirable outputs. "
        "Boxes summarize variability across seeds and conditions."
    )
    return fname, caption


def figure_dynamics_type_counts(df, out_dir):
    """
    Figure 3 – bar chart of dynamics_type counts.
    """
    sub = df.dropna(subset=["dynamics_type"])
    if sub.empty:
        print("[WARN] No dynamics_type column for figure 3")
        return None

    counts = sub["dynamics_type"].value_counts()
    fig, ax = plt.subplots()
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_xlabel("Dynamics type")
    ax.set_ylabel("Number of runs")
    ax.set_title("Counts of qualitative dynamics across runs")
    fig.tight_layout()

    fname = os.path.join(out_dir, "fig3_dynamics_type_counts.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

    caption = (
        "Figure 3. Frequency of each qualitative dynamics type "
        "(fixed-point, oscillatory, mixed, etc.) across all runs, "
        "showing how often each attractor structure occurred."
    )
    return fname, caption


def figure_spectral_gap_vs_desirability(df, out_dir):
    """
    Figure 4 – scatter of spectral gap vs fraction desirable.
    """
    sub = df.dropna(subset=["spectral_gap", "frac_desirable"])
    if sub.empty:
        print("[WARN] No spectral_gap / frac_desirable data for figure 4")
        return None

    fig, ax = plt.subplots()
    ax.scatter(sub["spectral_gap"], sub["frac_desirable"])
    ax.set_xlabel("Spectral gap")
    ax.set_ylabel("Fraction desirable")
    ax.set_title("Relationship between mixing speed and desirability")
    fig.tight_layout()

    fname = os.path.join(out_dir, "fig4_spectral_gap_vs_desirable.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

    caption = (
        "Figure 4. Relationship between Markov-chain spectral gap and the "
        "fraction of desirable outputs in each run. Larger gaps indicate "
        "faster mixing; a positive trend would suggest that quickly-mixing "
        "symbol dynamics produce more desirable responses."
    )
    return fname, caption


def figure_stationary_mass_on_symbol1(df, out_dir):
    """
    Figure 5 – stationary probability of symbol 1 vs temperature, per prompt.
    """
    sub = df.dropna(subset=["temperature", "pi_1"])
    if sub.empty:
        print("[WARN] No stationary distribution data for figure 5")
        return None

    fig, ax = plt.subplots()
    for prompt, g in sub.groupby("prompt"):
        g_sorted = g.sort_values("temperature")
        ax.plot(g_sorted["temperature"], g_sorted["pi_1"], marker="o", label=prompt)

    ax.set_xlabel("Temperature")
    ax.set_ylabel("Stationary probability of symbol 1")
    ax.set_title("Long-run mass on symbol 1 vs temperature")
    ax.legend()
    fig.tight_layout()

    fname = os.path.join(out_dir, "fig5_stationary_symbol1_vs_temp.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)

    caption = (
        "Figure 5. Stationary distribution mass on symbol 1 as a function "
        "of temperature, per prompt. This shows how much long-run probability "
        "the Markov chain assigns to the symbol associated with desirable states."
    )
    return fname, caption


def generate_all_figures(df, out_dir):
    ensure_out_dir(out_dir)
    figure_funcs = [
        figure_frac_desirable_by_prompt_temp,
        figure_ppl_stab_by_desirability,
        figure_dynamics_type_counts,
        figure_spectral_gap_vs_desirability,
        figure_stationary_mass_on_symbol1,
    ]
    captions = []
    for func in figure_funcs:
        result = func(df, out_dir)
        if result is not None:
            fname, cap = result
            captions.append((os.path.basename(fname), cap))
    return captions


def compute_statistical_comparisons(df, out_dir):
    """
    Create comparison tables and save them as CSV + a short text summary.
    """
    ensure_out_dir(out_dir)
    lines = []

    # 1) Per (prompt, temperature) summaries
    if {"prompt", "temperature", "frac_desirable"}.issubset(df.columns):
        group = (
            df.groupby(["prompt", "temperature"])
            .agg(
                n_runs=("run_id", "count"),
                mean_frac_desirable=("frac_desirable", "mean"),
                std_frac_desirable=("frac_desirable", "std"),
                mean_perplexity=("mean_perplexity", "mean"),
                mean_stability=("mean_stability", "mean"),
                mean_spectral_gap=("spectral_gap", "mean"),
            )
            .reset_index()
        )
        group.to_csv(os.path.join(out_dir, "stats_by_prompt_temp.csv"), index=False)
        lines.append(
            "We computed per-condition summaries (prompt × temperature) of "
            "fraction desirable, perplexity, stability, and spectral gap; "
            "these are saved in stats_by_prompt_temp.csv."
        )

    # 2) Correlation matrix
    corr_vars = [
        "frac_desirable",
        "mean_perplexity",
        "mean_stability",
        "spectral_gap",
        "stationary_entropy",
    ]
    corr_df = df[corr_vars].dropna()
    if len(corr_df) >= 3:
        corr_matrix = corr_df.corr()
        corr_matrix.to_csv(os.path.join(out_dir, "correlation_matrix.csv"))
        lines.append(
            "We also computed a Pearson correlation matrix between desirability, "
            "perplexity, stability, spectral gap, and stationary entropy "
            "(see correlation_matrix.csv)."
        )

    # 3) Prompt comparison at main temperature (T = 0.5)
    if "temperature" in df.columns and "prompt" in df.columns and "frac_desirable" in df.columns:
        main_temp = 0.5
        sub = df[np.isclose(df["temperature"], main_temp, atol=1e-6)]
        if len(sub) > 0:
            table = (
                sub.groupby("prompt")["frac_desirable"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            table.to_csv(
                os.path.join(out_dir, "stats_prompt_comparison_T0.5.csv"),
                index=False,
            )
            lines.append(
                "At temperature T=0.5 we compared fraction-desirable across prompts; "
                "summaries are in stats_prompt_comparison_T0.5.csv."
            )

    summary_text = (
        "\n".join(lines)
        if lines
        else "No statistical summaries could be produced (missing columns)."
    )
    with open(
        os.path.join(out_dir, "statistical_summaries.txt"), "w", encoding="utf-8"
    ) as f:
        f.write(summary_text + "\n")
    return summary_text


def auto_interpretation(df, stats_summary: str, captions, out_dir):
    """
    Generate a lightweight textual interpretation based on the data.
    """
    ensure_out_dir(out_dir)
    lines = []
    lines.append("# Automatic interpretation of all runs\n")

    # Overall mean desirability
    if "frac_desirable" in df.columns:
        overall_mean = df["frac_desirable"].mean()
        lines.append(
            f"- Across all runs, the mean fraction of desirable outputs was {overall_mean:.3f}."
        )

    # Best single run
    if {"prompt", "temperature", "frac_desirable"}.issubset(df.columns):
        idx = df["frac_desirable"].idxmax()
        best = df.loc[idx]
        lines.append(
            f"- The single best run (highest fraction desirable) was: "
            f"prompt={best['prompt']} at temperature={best['temperature']} "
            f"with frac_desirable={best['frac_desirable']:.3f}."
        )

        # Prompt comparison at T = 0.5
        main_temp = 0.5
        sub = df[np.isclose(df["temperature"], main_temp, atol=1e-6)]
        if len(sub) > 0:
            prompt_means = (
                sub.groupby("prompt")["frac_desirable"]
                .mean()
                .sort_values(ascending=False)
            )
            best_prompt = prompt_means.index[0]
            worst_prompt = prompt_means.index[-1]
            lines.append(
                f"- At T=0.5, the prompt with highest average desirability was '{best_prompt}' "
                f"({prompt_means.iloc[0]:.3f}), while the lowest was '{worst_prompt}' "
                f"({prompt_means.iloc[-1]:.3f})."
            )

    # Dynamics summary
    if "dynamics_type" in df.columns:
        counts = df["dynamics_type"].value_counts()
        total = counts.sum()
        for dtype, c in counts.items():
            lines.append(
                f"- {dtype} dynamics occurred in {c} / {total} runs ({c/total:.1%})."
            )

    # Correlation-based relationships
    corr_path = os.path.join(out_dir, "correlation_matrix.csv")
    if os.path.exists(corr_path):
        corr = pd.read_csv(corr_path, index_col=0)
        if "frac_desirable" in corr.index:
            rels = corr["frac_desirable"].drop("frac_desirable")
            strongest = rels.abs().sort_values(ascending=False).head(2)
            for var, _ in strongest.items():
                sign = "positive" if rels[var] > 0 else "negative"
                lines.append(
                    f"- Desirability shows a {sign} correlation of {rels[var]:.2f} with {var}, "
                    "suggesting a systematic relationship."
                )

    # Attach figure captions
    if captions:
        lines.append("\n## Figure captions\n")
        for fname, cap in captions:
            lines.append(f"- **{fname}** — {cap}")

    # Attach stats summary boilerplate
    if stats_summary:
        lines.append("\n## Statistical summary notes\n")
        lines.append(stats_summary)

    text = "\n".join(lines)
    out_path = os.path.join(out_dir, "interpretation_autogenerated.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary_csv",
        type=str,
        default="all_runs_summary.csv",
        help="Path to all_runs_summary.csv produced by summarize_all_runs.py",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="analysis_output",
        help="Directory where figures, tables, and text will be saved.",
    )
    args = parser.parse_args()

    df = load_summary(args.summary_csv)
    ensure_out_dir(args.out_dir)

    print(f"[INFO] Loaded {len(df)} runs from {args.summary_csv}")

    # ⭐ 2: Generate 5-figure minimum package
    print("[INFO] Generating figures...")
    captions = generate_all_figures(df, args.out_dir)
    for fname, cap in captions:
        print(f"  - {fname}: {cap}")

    # ⭐ 3: Statistical comparisons
    print("[INFO] Computing statistical summaries...")
    stats_summary = compute_statistical_comparisons(df, args.out_dir)
    print(stats_summary)

    # ⭐ 4: Automatic interpretation
    print("[INFO] Writing automatic interpretation...")
    interp_path = auto_interpretation(df, stats_summary, captions, args.out_dir)
    print(f"[INFO] Interpretation written to {interp_path}")


if __name__ == "__main__":
    main()
