# =====================
# PART 2. ML PORTION v2
# =====================
#
# Goal:
#   - Take NLP outputs (perplexity, length, stability, symbol)
#   - Define "desirable" = low perplexity + low instability
#   - Train logistic regression to predict desirability
#   - Save per-sample predictions in ml_output.csv, with Q_class
#
# Usage example:
#   python ml_portion_v2.py --nlp_dir nlp_run --out_dir ml_run
#
# Notes:
#   - This is a cleaned-up version of ml_portion_desirability.py
#   - Output file name + Q_class column are aligned with
#     symbolic_dynamics_analysis_v2.py.

import argparse
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nlp_dir",
        type=str,
        default="nlp_run",
        help="Directory containing nlp_states.csv + quality_scores.csv",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="ml_run",
        help="Where to save ML outputs (including ml_output.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/test split and classifier",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # LOAD NLP OUTPUTS
    # ------------------------------------------------------------------
    print(f"\n[INFO] Loading NLP results from: {args.nlp_dir}")
    df_states = pd.read_csv(os.path.join(args.nlp_dir, "nlp_states.csv"))
    df_qual = pd.read_csv(os.path.join(args.nlp_dir, "quality_scores.csv"))

    # Join on index: sentence, symbol from df_states;
    # perplexity, length, stability from df_qual
    df = df_states.join(df_qual[["perplexity", "length", "stability"]])
    print(f"[INFO] Loaded {len(df)} samples.\n")

    # Replace inf / NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(df.median(numeric_only=True))

    # ------------------------------------------------------------------
    # DEFINE "DESIRABLE" = LOW PERPLEXITY & LOW INSTABILITY
    # ------------------------------------------------------------------
    # Lower third for each; intersection is desirable=1
    p_low = df["perplexity"].quantile(1 / 3)
    s_low = df["stability"].quantile(1 / 3)

    df["desirable"] = (
        (df["perplexity"] <= p_low) &
        (df["stability"] <= s_low)
    ).astype(int)

    unique_classes = np.unique(df["desirable"].values)
    if len(unique_classes) < 2:
        print("[WARN] Only one class present in 'desirable'.")
        print("[WARN] Skipping ML training; copying labels as y_pred/Q_class.")
        df["y_pred"] = df["desirable"]
        df["Q_class"] = df["y_pred"]
        out_csv = os.path.join(args.out_dir, "ml_output.csv")
        df.to_csv(out_csv, index=False)
        print(f"[INFO] Trivial ML results saved to: {out_csv}")
        return

    # ------------------------------------------------------------------
    # FEATURES & LABELS
    # ------------------------------------------------------------------
    X = df[["perplexity", "length", "stability"]].values
    y = df["desirable"].values

    # ------------------------------------------------------------------
    # TRAIN / TEST SPLIT (70/30) + SCALING
    # ------------------------------------------------------------------
    try:
        stratify_arg = y if len(np.unique(y)) > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,      # 70/30 split
            random_state=args.seed,
            stratify=stratify_arg,
        )
    except ValueError as e:
        print(f"[WARN] Stratified split failed: {e}")
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=args.seed,
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(args.out_dir, "scaler.pkl"))
    print(f"[INFO] Saved scaler → {os.path.join(args.out_dir, 'scaler.pkl')}")

    # ------------------------------------------------------------------
    # LOGISTIC REGRESSION TRAINING
    # ------------------------------------------------------------------
    clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        multi_class="auto",
        random_state=args.seed,
    )
    clf.fit(X_train_scaled, y_train)
    joblib.dump(clf, os.path.join(args.out_dir, "classifier.pkl"))
    print(f"[INFO] Saved classifier → {os.path.join(args.out_dir, 'classifier.pkl')}")

    # ------------------------------------------------------------------
    # EVALUATION ON HELD-OUT TEST SET
    # ------------------------------------------------------------------
    y_test_pred = clf.predict(X_test_scaled)
    print("\n----- CLASSIFICATION REPORT (test set, desirable vs not) -----\n")
    print(classification_report(y_test, y_test_pred, digits=3))

    print("\n----- CONFUSION MATRIX (test set) -----\n")
    print(confusion_matrix(y_test, y_test_pred))

    summary_path = os.path.join(args.out_dir, "ml_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=== CLASSIFICATION REPORT (test set) ===\n")
        f.write(classification_report(y_test, y_test_pred, digits=3))
        f.write("\n\n=== CONFUSION MATRIX (test set) ===\n")
        f.write(str(confusion_matrix(y_test, y_test_pred)))
    print(f"[INFO] Saved ML summary → {summary_path}")

    # ROC / AUC
    try:
        y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]
        auc = roc_auc_score(y_test, y_test_prob)
        print(f"\nAUC (test set, desirable=1 vs not=0): {auc:.3f}")

        fpr, tpr, _ = roc_curve(y_test, y_test_prob)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve (desirable vs not, test set)")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "roc_curve_desirable.png"))
        plt.close()
    except Exception as e:
        print(f"[WARN] ROC / AUC calculation skipped: {e}")

    # ------------------------------------------------------------------
    # 5-FOLD CROSS-VALIDATION (ACCURACY)
    # ------------------------------------------------------------------
    scaler_all = scaler  # reuse fitted scaler
    X_all_scaled = scaler_all.transform(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    cv_scores = cross_val_score(
        clf,
        X_all_scaled,
        y,
        cv=skf,
        scoring="accuracy",
    )
    print("\n[INFO] 5-fold CV accuracy (on all data, scaled):")
    print("  scores:", np.round(cv_scores, 3))
    print(f"  mean = {cv_scores.mean():.3f}, std = {cv_scores.std():.3f}")

    # ------------------------------------------------------------------
    # SAVE PREDICTIONS FOR ALL SAMPLES (FOR DYNAMICS)
    # ------------------------------------------------------------------
    y_all_pred = clf.predict(X_all_scaled)
    df["y_pred"] = y_all_pred
    df["Q_class"] = df["y_pred"]  # dynamics script will use this

    out_csv = os.path.join(args.out_dir, "ml_output.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n[INFO] Full ML results saved to: {out_csv}\n")


if __name__ == "__main__":
    main()
