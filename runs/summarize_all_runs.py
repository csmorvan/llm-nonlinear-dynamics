import argparse
import os
import re
import json
import numpy as np
import pandas as pd


def parse_run_id(run_id):
    """
    Robust temperature parser that accepts:
      - jesus_T0_001_seed1   → T = 0.001
      - jesus_T0_3_seed1     → T = 0.3
      - jesus_T0_500_seed1   → T = 0.500
      - jesus_T0.3_seed1     → T = 0.3
      - moon_landing_T0.7_seed2 → T = 0.7
    """

    # Pattern A: underscore format T0_500, T0_3, T0_001, etc.
    m = re.match(r"(.+)_T(\d+)_(\d+)_seed(\d+)", run_id)
    if m:
        prompt = m.group(1)
        whole = m.group(2)
        fraction = m.group(3)
        try:
            T_val = float(f"{whole}.{fraction}")
        except:
            T_val = None
        seed = int(m.group(4))
        return prompt, T_val, seed

    # Pattern B: dot format T0.5, T0.7, T0.3, T0.001, etc.
    m = re.match(r"(.+)_T(\d+\.\d+)_seed(\d+)", run_id)
    if m:
        prompt = m.group(1)
        try:
            T_val = float(m.group(2))
        except:
            T_val = None
        seed = int(m.group(3))
        return prompt, T_val, seed

    # Pattern C: underscore whole + underscore fraction but fraction is single digit (T0_5)
    m = re.match(r"(.+)_T(\d+)_(\d)_seed(\d+)", run_id)
    if m:
        prompt = m.group(1)
        whole = m.group(2)
        fraction = m.group(3)
        try:
            T_val = float(f"{whole}.{fraction}")
        except:
            T_val = None
        seed = int(m.group(4))
        return prompt, T_val, seed

    # If nothing matches
    return run_id, None, None



def load_spectral_gap(path):
    if not os.path.exists(path):
        return None
    gap = None
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.lower().startswith("spectral gap"):
                # e.g. "Spectral gap: 0.03054"
                parts = line.split(":")
                if len(parts) == 2:
                    try:
                        gap = float(parts[1])
                    except ValueError:
                        pass
    return gap


def summarize_one_run(run_root):
    """
    Given something like 'runs/jesus_T0_500_seed1', load
    nlp_run, ml_run, dyn_run and return a dict of metrics.
    """
    run_id = os.path.basename(run_root)
    prompt, T_val, seed = parse_run_id(run_id)

    nlp_dir = os.path.join(run_root, "nlp_run")
    ml_dir = os.path.join(run_root, "ml_run")
    dyn_dir = os.path.join(run_root, "dyn_run")

    if not (os.path.isdir(nlp_dir) and os.path.isdir(ml_dir) and os.path.isdir(dyn_dir)):
        return None  # skip incomplete runs

    # ---------------- NLP ----------------
    states_path = os.path.join(nlp_dir, "nlp_states.csv")
    qual_path = os.path.join(nlp_dir, "quality_scores.csv")
    df_states = pd.read_csv(states_path)
    df_qual = pd.read_csv(qual_path)

    num_sentences = len(df_states)
    # basic NLP stats
    mean_ppl = df_qual["perplexity"].mean()
    std_ppl = df_qual["perplexity"].std()
    mean_stab = df_qual["stability"].mean()
    std_stab = df_qual["stability"].std()

    # symbol distribution (normalized counts)
    sym_counts = df_states["symbol"].value_counts(normalize=True).to_dict()

    # ---------------- ML -----------------
    ml_path = os.path.join(ml_dir, "ml_output.csv")
    df_ml = pd.read_csv(ml_path)

    if "Q_class" in df_ml.columns:
        q = df_ml["Q_class"].values
    elif "y_pred" in df_ml.columns:
        q = df_ml["y_pred"].values
    else:
        q = None

    frac_desirable = float(np.mean(q)) if q is not None else None

    # mean perplexity / stability for desirable vs not
    mean_ppl_des = mean_ppl_nondes = None
    mean_stab_des = mean_stab_nondes = None
    if q is not None:
        mask_des = q == 1
        if mask_des.any():
            mean_ppl_des = df_qual.loc[mask_des, "perplexity"].mean()
            mean_stab_des = df_qual.loc[mask_des, "stability"].mean()
        if (~mask_des).any():
            mean_ppl_nondes = df_qual.loc[~mask_des, "perplexity"].mean()
            mean_stab_nondes = df_qual.loc[~mask_des, "stability"].mean()

    # ---------------- Dynamics -----------
    summary_json = os.path.join(dyn_dir, "simple_dynamics_summary.json")
    if os.path.exists(summary_json):
        with open(summary_json, "r") as f:
            dyn_summary = json.load(f)
    else:
        dyn_summary = {}

    dynamics_type = dyn_summary.get("dynamics_type")
    settle_index = dyn_summary.get("settle_index")
    num_symbols = dyn_summary.get("num_symbols")

    # stationary distribution
    stat_path = os.path.join(dyn_dir, "stationary_distribution.csv")
    pi_0 = pi_1 = pi_2 = pi_3 = None
    stat_entropy = None
    if os.path.exists(stat_path):
        df_pi = pd.read_csv(stat_path)
        pi_map = dict(zip(df_pi["symbol"], df_pi["pi"]))
        pi_0 = pi_map.get(0)
        pi_1 = pi_map.get(1)
        pi_2 = pi_map.get(2)
        pi_3 = pi_map.get(3)
        vals = np.array(list(pi_map.values()), dtype=float)
        vals = vals[vals > 0]
        if len(vals) > 0:
            stat_entropy = float(-(vals * np.log2(vals)).sum())

    spectral_gap = load_spectral_gap(os.path.join(dyn_dir, "spectral_analysis.txt"))

    # ---------------- Collect row --------
    row = {
        "run_id": run_id,
        "prompt": prompt,
        "temperature": T_val,
        "seed": seed,
        # NLP
        "num_sentences": num_sentences,
        "mean_perplexity": mean_ppl,
        "std_perplexity": std_ppl,
        "mean_stability": mean_stab,
        "std_stability": std_stab,
        # ML
        "frac_desirable": frac_desirable,
        "mean_ppl_desirable": mean_ppl_des,
        "mean_ppl_not_desirable": mean_ppl_nondes,
        "mean_stab_desirable": mean_stab_des,
        "mean_stab_not_desirable": mean_stab_nondes,
        # Dynamics
        "dynamics_type": dynamics_type,
        "settle_index": settle_index,
        "num_symbols_trace": num_symbols,
        "spectral_gap": spectral_gap,
        "pi_0": pi_0,
        "pi_1": pi_1,
        "pi_2": pi_2,
        "pi_3": pi_3,
        "stationary_entropy": stat_entropy,
    }

    # also include normalized symbol frequencies as symfreq_k
    for k, v in sym_counts.items():
        row[f"symfreq_{k}"] = v

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_dir",
        type=str,
        default="runs",
        help="Directory containing one subfolder per experiment run.",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default="all_runs_summary.csv",
        help="Where to save the aggregated summary CSV.",
    )
    args = parser.parse_args()

    rows = []

    for name in sorted(os.listdir(args.base_dir)):
        run_root = os.path.join(args.base_dir, name)
        if not os.path.isdir(run_root):
            continue
        row = summarize_one_run(run_root)
        if row is not None:
            rows.append(row)

    if not rows:
        print("[WARN] No complete runs found.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(f"[INFO] Saved summary for {len(df)} runs → {args.out_csv}")

    # quick terminal summaries to help you think about the report
    # mean fraction desirable per (prompt, temperature)
    if "prompt" in df.columns and "temperature" in df.columns:
        print("\n[INFO] Mean desirable fraction by prompt + temperature:")
        print(
            df.groupby(["prompt", "temperature"])["frac_desirable"]
            .mean()
            .round(3)
        )

    # how often each dynamics type appears
    if "dynamics_type" in df.columns:
        print("\n[INFO] Dynamics type counts:")
        print(df["dynamics_type"].value_counts())


if __name__ == "__main__":
    main()
