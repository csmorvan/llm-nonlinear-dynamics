# ====================
# PART 1. NLP PORTION
# ====================
#
# Main goals:
#   - sentence segmentation (assumes one sentence / response per line)
#   - TF-IDF char-level vectorization
#   - KMeans clustering → symbolic states
#   - coherence / stability / perplexity metrics
#   - saves embeddings, states, quality scores
#
# Usage example:
#   python nlp_portion_v2.py --in_txt responses.txt --out_dir nlp_run
#
# This v2 version:
#   - removes the static vs trajectory branching
#   - treats ANY text file as "one run"
#   - keeps GPT-2 perplexity + rolling stability as before

import argparse
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch
import os


# -------------------------------------------------------------------
# Perplexity helper
# -------------------------------------------------------------------
def compute_perplexity(sentence, tokenizer, model):
    """
    Compute token-level perplexity of a sentence using GPT-2.

    Parameters
    ----------
    sentence : str
        Input sentence.
    tokenizer : GPT2TokenizerFast
        Tokenizer for GPT-2.
    model : GPT2LMHeadModel
        GPT-2 language model.

    Returns
    -------
    float
        Perplexity value (exp(loss)).
    """
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss.item()
    return float(np.exp(loss))


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in_txt",
        type=str,
        default="input_expanded.txt",
        help="Path to a plain-text file with one sentence/response per line.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="nlp_run",
        help="Output directory for NLP artifacts.",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=4,
        help="Number of KMeans clusters (symbolic states).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for KMeans and any other stochastic components.",
    )
    args = parser.parse_args()

    # Directory for saving
    os.makedirs(args.out_dir, exist_ok=True)

    # -------------------------------------------------------------------
    # Load sentences (one per line)
    # -------------------------------------------------------------------
    print(f"\n[INFO] Loading input from: {args.in_txt}\n")
    with open(args.in_txt, "r", encoding="utf-8") as f:
        raw_lines = [l.strip() for l in f.readlines() if l.strip()]

    df = pd.DataFrame({"sentence": raw_lines})
    print(f"[INFO] Loaded {len(df)} sentences.\n")

    # -------------------------------------------------------------------
    # TF-IDF CHAR N-GRAM EMBEDDINGS
    # -------------------------------------------------------------------
    print("[INFO] Computing TF-IDF char-level embeddings...")
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 7))
    X = vectorizer.fit_transform(df["sentence"])

    # Save vectorizer for reuse (e.g. in other runs or analysis)
    vec_path = os.path.join(args.out_dir, "vectorizer.pkl")
    joblib.dump(vectorizer, vec_path)
    print(f"[INFO] Saved TF-IDF vectorizer → {vec_path}")

    # -------------------------------------------------------------------
    # KMEANS CLUSTERING → SYMBOLIC STATES
    # -------------------------------------------------------------------
    print(f"[INFO] Running KMeans with k={args.clusters}, seed={args.seed}...")
    km = KMeans(n_clusters=args.clusters, random_state=args.seed)
    labels = km.fit_predict(X)

    df["symbol"] = labels

    states_csv = os.path.join(args.out_dir, "nlp_states.csv")
    df.to_csv(states_csv, index=False)
    print(f"[INFO] Saved symbolic states → {states_csv}")

    # -------------------------------------------------------------------
    # Load GPT-2 for perplexity
    # -------------------------------------------------------------------
    print("[INFO] Loading GPT-2 for perplexity computation...")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    # -------------------------------------------------------------------
    # QUALITY METRICS: perplexity, length, stability
    # -------------------------------------------------------------------
    print("[INFO] Computing perplexity / length / stability metrics...")
    perplexities = []
    sent_lens = []

    for s in df["sentence"]:
        perplexities.append(compute_perplexity(s, tokenizer, model))
        sent_lens.append(len(s))

    df["perplexity"] = perplexities
    df["length"] = sent_lens

    # Rolling std of perplexity as a crude "stability" measure
    df["stability"] = df["perplexity"].rolling(3, min_periods=1).std()

    qual_csv = os.path.join(args.out_dir, "quality_scores.csv")
    df[["sentence", "symbol", "perplexity", "length", "stability"]].to_csv(
        qual_csv, index=False
    )
    print(f"[INFO] Saved quality metrics → {qual_csv}")

    # -------------------------------------------------------------------
    # Save embeddings for PCA/dynamics
    # -------------------------------------------------------------------
    emb_path = os.path.join(args.out_dir, "embeddings.npy")
    np.save(emb_path, X.toarray())
    print(f"[INFO] Saved embeddings → {emb_path}")

    print("\n[INFO] NLP processing complete.")
    print(f"[INFO] All outputs saved in: {args.out_dir}\n")


if __name__ == "__main__":
    main()
