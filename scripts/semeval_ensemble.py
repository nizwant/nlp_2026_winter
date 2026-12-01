"""Combine per-technique scores from several runs (and TF-IDF) into one prediction.

    docker compose run --rm dev python scripts/semeval_ensemble.py \
        --runs gemma4_e2b_perlabel gemma4_e2b_list_think_t1_s5 --tfidf

Each source gives a score per (paragraph, technique): P(Yes) for perlabel runs, the vote share
for multi-sample list runs, 0/1 for single-sample list runs, and the TF-IDF + logistic regression
probability (fit on pool) with --tfidf. One logistic regression over all (paragraph, technique)
pairs combines them; one-hot technique columns give every technique its own bias, which corrects
the per-technique over- and under-prediction of the LLM.

The combiner is fit on val only. Val metrics come from 5-fold out-of-fold predictions grouped by
article, so they are honest; the thresholds are tuned on those out-of-fold scores, and the model
refit on all of val is applied unchanged to dev.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from routing.semeval import (
    ROOT,
    apply_thresholds,
    evaluate,
    label_names,
    load,
    to_matrix,
    tune_thresholds,
)

RUNS = ROOT / "outputs" / "semeval_pl"


def run_scores(run: str, role: str, ids: list[str], labels: list[str]) -> np.ndarray:
    rows = {}
    with open(RUNS / run / f"predictions_{role}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if "scores" in r:
                rows[r["id"]] = [r["scores"][l] for l in labels]
            elif "votes" in r:
                rows[r["id"]] = [r["votes"][l] for l in labels]
            else:
                rows[r["id"]] = [float(l in r["pred"]) for l in labels]
    return np.array([rows[i] for i in ids])


def tfidf_scores(pool, items, labels: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    x_pool, x = vec.fit_transform(pool.text), vec.transform(items.text)
    y = to_matrix(pool.labels, labels)
    out = np.zeros((len(items), len(labels)))
    for j in range(len(labels)):
        if y[:, j].any():
            clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)
            out[:, j] = clf.fit(x_pool, y[:, j]).predict_proba(x)[:, 1]
    return out


def design(sources: list[np.ndarray], n_labels: int) -> np.ndarray:
    """Rows = (paragraph, technique) pairs: source scores, then technique one-hot."""
    n = sources[0].shape[0]
    feats = np.stack([s.reshape(-1) for s in sources], axis=1)
    onehot = np.tile(np.eye(n_labels), (n, 1))
    return np.hstack([feats, onehot])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run names under outputs/semeval_pl")
    ap.add_argument("--tfidf", action="store_true", help="add TF-IDF + LR probabilities as a source")
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    df, labels = load(), label_names()
    pool, val, dev = (df[df.role == r] for r in ("pool", "val", "dev"))
    names = list(args.runs) + (["tfidf"] if args.tfidf else [])
    src = {role: [run_scores(r, role, list(items.id), labels) for r in args.runs] for role, items in
           (("val", val), ("dev", dev))}
    if args.tfidf:
        src["val"].append(tfidf_scores(pool, val, labels))
        src["dev"].append(tfidf_scores(pool, dev, labels))

    L = len(labels)
    x_val, x_dev = design(src["val"], L), design(src["dev"], L)
    y_val = to_matrix(val.labels, labels).reshape(-1)
    groups = np.repeat(val.article_id.to_numpy(), L)

    def model():
        return LogisticRegression(C=args.C, max_iter=5000)

    oof = np.zeros(len(y_val))
    for tr, te in GroupKFold(n_splits=5).split(x_val, y_val, groups):
        oof[te] = model().fit(x_val[tr], y_val[tr]).predict_proba(x_val[te])[:, 1]
    oof = oof.reshape(len(val), L)
    thresholds = tune_thresholds(oof, val.labels, labels)
    final = model().fit(x_val, y_val)
    p_dev = final.predict_proba(x_dev)[:, 1].reshape(len(dev), L)

    m_val = evaluate(val.labels, apply_thresholds(oof, thresholds, labels), labels)
    m_dev = evaluate(dev.labels, apply_thresholds(p_dev, thresholds, labels), labels)
    weights = {n: round(float(w), 3) for n, w in zip(names, final.coef_[0][: len(names)])}

    name = "ens_" + "+".join(names)
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(
        {"sources": names, "weights": weights, "val_oof": m_val, "dev": m_dev,
         "thresholds": dict(zip(labels, map(float, thresholds)))}, indent=2) + "\n")
    print(f"{name}\n  source weights: {weights}")
    for role, m in (("val (out-of-fold)", m_val), ("dev", m_dev)):
        print(f"  {role}: micro-F1 {m['micro_f1']:.3f} (P {m['micro_precision']:.3f}, R {m['micro_recall']:.3f}), "
              f"macro-F1 {m['macro_f1']:.3f}, exact {m['exact_match']:.3f}, "
              f"labels/item {m['predicted_labels_per_item']:.2f} (gold {m['gold_labels_per_item']:.2f})")


if __name__ == "__main__":
    main()
