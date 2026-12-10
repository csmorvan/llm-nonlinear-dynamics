# =========================
# PART 3. DYNAMICS PORTION
# =========================
#
# Main goals:
#   - Build Markov-style transition matrix over symbolic states
#   - Compute stationary distribution / spectral gap
#   - Simple "dynamics type" classification (fixed, oscillatory, mixed)
#   - Time-to-settle (if there is a final attractor)
#   - PCA phase portrait of embeddings with flow arrows
#
# Usage example (for any run):
#   python symbolic_dynamics_analysis_v2.py \
#       --nlp_dir nlp_run \
#       --ml_dir  ml_run \
#       --out_dir dyn_run --show_plots
#
# Notes:
#   - This v2 version removes explicit "static vs trajectory" wording.
#   - You can run it on ANY experiment; comparison between experiments
#     now happens in your writeup rather than inside the code.

import argparse
import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

sns.set(style="whitegrid")


# --------------------------------------------------------------
# Helpers
# --------------------------------------------------------------
def build_transition_matrix(symbols):
    """
    Construct transition matrix T over symbolic states.

    Parameters
    ----------
    symbols : pd.Series
        Sequence of integer (or categorical) symbols.

    Returns
    -------
    T_norm : np.ndarray, shape (n_states, n_states)
        Row-stochastic transition matrix.
    unique : list
        Sorted list of unique symbols in the trajectory.
    """
    unique = sorted(symbols.unique())
    n = len(unique)
    idx_map = {s: i for i, s in enumerate(unique)}

    M = np.zeros((n, n), dtype=float)
    for a, b in zip(symbols[:-1], symbols[1:]):
        i, j = idx_map[a], idx_map[b]
        M[i, j] += 1

    # normalize rows to get probabilities
    row_sums = M.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    T_norm = M / row_sums
    return T_norm, unique


def stationary_distribution(T):
    """
    Solve for stationary distribution π satisfying T^T π = π.

    Parameters
    ----------
    T : np.ndarray
        Row-stochastic transition matrix.

    Returns
    -------
    pi : np.ndarray
        Stationary probability distribution over states.
    """
    eigvals, eigvecs = np.linalg.eig(T.T)
    idx = np.argmin(np.abs(eigvals - 1))
    pi = np.real(eigvecs[:, idx])
    pi = np.abs(pi)
    pi /= pi.sum()
    return pi


def classify_dynamics_simple(symbols):
    """
    Very simple qualitative classification of the symbolic dynamics.

    Rules (heuristic):
      - "fixed_attractor": last 3 symbols are identical
      - "oscillatory": last few symbols mostly use ≤ 2 distinct states
      - "mixed": otherwise
    """
    if len(symbols) == 0:
        return "unknown"

    tail = symbols[-6:].tolist()

    # fixed attractor
    if len(tail) >= 3 and len(set(tail[-3:])) == 1:
        return "fixed_attractor"

    # oscillation detection (up to 2 states in recent history)
    if len(set(tail)) <= 2:
        return "oscillatory"

    return "mixed"


def time_to_settle(symbols):
    """
    If the final state is an attractor with run length ≥ 3,
    return the index where that final run begins. Otherwise None.
    """
    if len(symbols) == 0:
        return None

    last = symbols.iloc[-1]
    count = 0
    for i in range(len(symbols) - 1, -1, -1):
        if symbols.iloc[i] == last:
            count += 1
        else:
            break

    if count >= 3:
        return len(symbols) - count
    return None


def plot_pca_phase(embeddings, savepath, symbols, qclass=None):
    """
    Create a 2D PCA phase portrait with arrows indicating
    step-to-step flow in embedding space.

    Parameters
    ----------
    embeddings : np.ndarray, shape (T, D)
        Embeddings array from NLP portion.
    savepath : str
        Output path for PNG figure.
    symbols : pd.Series
        Symbol labels per time step (used for coloring).
    qclass : array-like or None
        Optional quality class labels for coloring instead of symbols.
    """
    pca = PCA(n_components=2)
    X2 = pca.fit_transform(embeddings)

    plt.figure(figsize=(8, 6))
    plt.title("PCA Trajectory with Flow Arrows", fontsize=14)

    if qclass is None:
        colors = symbols
        plt.scatter(X2[:, 0], X2[:, 1], c=colors, cmap="tab10")
        cbar = plt.colorbar()
        cbar.set_label("Symbol", rotation=270, labelpad=15)
    else:
        colors = qclass
        plt.scatter(X2[:, 0], X2[:, 1], c=colors, cmap="viridis")
        cbar = plt.colorbar()
        cbar.set_label("Q_class", rotation=270, labelpad=15)

    # draw arrows for flow
    for i in range(len(X2) - 1):
        plt.arrow(
            X2[i, 0],
            X2[i, 1],
            X2[i + 1, 0] - X2[i, 0],
            X2[i + 1, 1] - X2[i, 1],
            color="black",
            alpha=0.3,
            width=0.002,
            length_includes_head=True,
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(savepath, dpi=200)
    plt.close()


# --------------------------------------------------------------
# Main
# --------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nlp_dir",
        type=str,
        default="nlp_run",
        help="Directory containing nlp_states.csv, quality_scores.csv, embeddings.npy",
    )
    parser.add_argument(
        "--ml_dir",
        type=str,
        default="ml_run",
        help="Directory containing ml_output.csv with Q_class or y_pred.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="dyn_run",
        help="Output directory for dynamics analysis.",
    )
    parser.add_argument(
        "--show_plots",
        action="store_true",
        help="If set, save additional visualization plots in out_dir.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\n[INFO] Loading NLP from: {args.nlp_dir}")
    print(f"[INFO] Loading ML  from: {args.ml_dir}")

    # ------------------------------------------------------------------
    # Load NLP + ML data
    # ------------------------------------------------------------------
    df_states = pd.read_csv(os.path.join(args.nlp_dir, "nlp_states.csv"))
    df_qual = pd.read_csv(os.path.join(args.nlp_dir, "quality_scores.csv"))
    df_ml = pd.read_csv(os.path.join(args.ml_dir, "ml_output.csv"))

    df = df_states.copy()
    df["perplexity"] = df_qual["perplexity"]
    df["length"] = df_qual["length"]
    df["stability"] = df_qual["stability"]

    # prefer Q_class if present; otherwise use y_pred
    if "Q_class" in df_ml.columns:
        df["Q_class"] = df_ml["Q_class"]
    elif "y_pred" in df_ml.columns:
        df["Q_class"] = df_ml["y_pred"]
    else:
        raise ValueError("ml_output.csv must contain either 'Q_class' or 'y_pred'.")

    symbols = df["symbol"]
    qclass = df["Q_class"]

    # --------------------------------------------------------------
    # TRANSITION MATRIX
    # --------------------------------------------------------------
    T, unique = build_transition_matrix(symbols)
    trans_path = os.path.join(args.out_dir, "transition_matrix.csv")
    pd.DataFrame(T, index=unique, columns=unique).to_csv(trans_path)
    print(f"[INFO] Saved transition matrix → {trans_path}")

    # --------------------------------------------------------------
    # STATIONARY DISTRIBUTION
    # --------------------------------------------------------------
    pi = stationary_distribution(T)
    pi_path = os.path.join(args.out_dir, "stationary_distribution.csv")
    pd.DataFrame({"symbol": unique, "pi": pi}).to_csv(pi_path, index=False)
    print(f"[INFO] Saved stationary distribution → {pi_path}")

    # --------------------------------------------------------------
    # SPECTRAL ANALYSIS
    # --------------------------------------------------------------
    eigvals, _ = np.linalg.eig(T.T)
    eigvals_real = np.real(eigvals)
    spectral_gap = (
        1 - sorted(eigvals_real)[-2] if len(eigvals_real) > 1 else None
    )

    spec_path = os.path.join(args.out_dir, "spectral_analysis.txt")
    with open(spec_path, "w") as f:
        f.write("Eigenvalues (real part):\n")
        for v in eigvals_real:
            f.write(f"{v:.4f}\n")
        f.write(f"\nSpectral gap: {spectral_gap}\n")
    print(f"[INFO] Saved spectral analysis → {spec_path}")

    # --------------------------------------------------------------
    # SIMPLE DYNAMICS CLASSIFICATION
    # --------------------------------------------------------------
    dynamics_type = classify_dynamics_simple(symbols)

    # --------------------------------------------------------------
    # TIME TO SETTLE
    # --------------------------------------------------------------
    settle_idx = time_to_settle(symbols)

    summary = {
        "dynamics_type": dynamics_type,
        "settle_index": int(settle_idx) if settle_idx is not None else None,
        "num_symbols": int(len(symbols)),
    }

    summary_path = os.path.join(args.out_dir, "simple_dynamics_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[INFO] Saved simple dynamics summary → {summary_path}")

    # --------------------------------------------------------------
    # PCA TRAJECTORY PHASE PLOT
    # --------------------------------------------------------------
    emb = np.load(os.path.join(args.nlp_dir, "embeddings.npy"))
    phase_path = os.path.join(args.out_dir, "phase_portrait.png")
    plot_pca_phase(emb, phase_path, symbols=symbols, qclass=None)
    print(f"[INFO] Saved PCA phase portrait → {phase_path}")

    # --------------------------------------------------------------
    # EXTRA VISUALIZATION (OPTIONAL)
    # --------------------------------------------------------------
    if args.show_plots:
        print("[INFO] Saving additional visualization plots...")

        # Transition Matrix Heatmap
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            pd.DataFrame(T, index=unique, columns=unique),
            annot=True,
            cmap="mako",
            fmt=".2f",
        )
        plt.title("Transition Matrix Heatmap")
        heatmap_path = os.path.join(args.out_dir, "transition_heatmap.png")
        plt.savefig(heatmap_path, dpi=200)
        plt.close()

        # Stationary Distribution Bar Plot
        plt.figure(figsize=(6, 4))
        plt.bar(unique, pi)
        plt.title("Stationary Distribution")
        plt.xlabel("Symbol")
        plt.ylabel("Probability")
        stat_plot_path = os.path.join(
            args.out_dir, "stationary_distribution_plot.png"
        )
        plt.savefig(stat_plot_path, dpi=200)
        plt.close()

        # Eigenvalues on real axis
        plt.figure(figsize=(6, 4))
        plt.scatter(eigvals_real, np.zeros_like(eigvals_real))
        plt.axhline(0, color="gray", linewidth=1)
        for v in eigvals_real:
            plt.text(v, 0.01, f"{v:.2f}", ha="center")
        plt.title("Eigenvalues (Real Part)")
        plt.xlabel("Real Part")
        plt.ylabel("Imag Axis (zeroed)")
        eig_plot_path = os.path.join(
            args.out_dir, "eigenvalues_real_axis.png"
        )
        plt.savefig(eig_plot_path, dpi=200)
        plt.close()

        # Symbol trajectory over time
        plt.figure(figsize=(10, 3))
        plt.plot(symbols, marker="o", linestyle="-")
        plt.title("Symbol Trajectory Over Time")
        plt.xlabel("Step")
        plt.ylabel("Symbol")
        sym_traj_path = os.path.join(args.out_dir, "symbol_trajectory.png")
        plt.savefig(sym_traj_path, dpi=200)
        plt.close()

        # Q_class trajectory
        plt.figure(figsize=(10, 3))
        plt.plot(qclass, marker="o")
        plt.title("Q_class Trajectory Over Time")
        plt.xlabel("Step")
        plt.ylabel("Q_class")
        q_traj_path = os.path.join(args.out_dir, "qclass_trajectory.png")
        plt.savefig(q_traj_path, dpi=200)
        plt.close()

        print("[INFO] Extra plots saved in:", args.out_dir)

    print("\n[INFO] Dynamics analysis complete.")
    print(f"[INFO] Outputs saved in: {args.out_dir}\n")


if __name__ == "__main__":
    main()
