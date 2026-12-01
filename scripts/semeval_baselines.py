"""Reference points for SemEval-2023 Task 3 (PL): no LLM involved.

    docker compose run --rm dev python scripts/semeval_baselines.py

  empty     predict no technique for every paragraph
  tfidf_lr  character n-gram TF-IDF + one-vs-rest logistic regression, fit on pool
  knn_vote  labels of the k most similar pool paragraphs (TF-IDF cosine), weighted vote

Thresholds are tuned on val and applied unchanged to dev. Writes outputs/semeval_pl/baselines.json.
"""

import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from routing.semeval import (
    ROOT,
    apply_thresholds,
    evaluate,
    label_names,
    load,
    to_matrix,
    tune_thresholds,
)


def main() -> None:
    df = load()
    labels = label_names()
    pool, val, dev = (df[df.role == r] for r in ("pool", "val", "dev"))
    print(f"pool {len(pool)}, val {len(val)}, dev {len(dev)} paragraphs")

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    x_pool = vec.fit_transform(pool.text)
    x_val, x_dev = vec.transform(val.text), vec.transform(dev.text)
    y_pool = to_matrix(pool.labels, labels)

    def lr_scores(x):
        out = np.zeros((x.shape[0], len(labels)))
        for j in range(len(labels)):
            if y_pool[:, j].sum() == 0:
                continue
            clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)
            out[:, j] = clf.fit(x_pool, y_pool[:, j]).predict_proba(x)[:, 1]
        return out

    def knn_scores(x, k=10):
        sims = (x @ x_pool.T).toarray()
        top = np.argsort(-sims, axis=1)[:, :k]
        w = np.take_along_axis(sims, top, axis=1)
        return np.einsum("nk,nkl->nl", w, y_pool[top]) / np.maximum(w.sum(1, keepdims=True), 1e-9)

    results = {"empty": {"val": evaluate(val.labels, [()] * len(val), labels),
                         "dev": evaluate(dev.labels, [()] * len(dev), labels)}}
    for name, fn in [("tfidf_lr", lr_scores), ("knn_vote", knn_scores)]:
        s_val, s_dev = fn(x_val), fn(x_dev)
        th = tune_thresholds(s_val, val.labels, labels)
        results[name] = {"val": evaluate(val.labels, apply_thresholds(s_val, th, labels), labels),
                         "dev": evaluate(dev.labels, apply_thresholds(s_dev, th, labels), labels)}

    print(f"\n{'method':10s} | {'val micro-F1':>12s} {'macro-F1':>8s} {'exact':>6s} | "
          f"{'dev micro-F1':>12s} {'macro-F1':>8s} {'exact':>6s}")
    for name, r in results.items():
        v, d = r["val"], r["dev"]
        print(f"{name:10s} | {v['micro_f1']:12.3f} {v['macro_f1']:8.3f} {v['exact_match']:6.3f} | "
              f"{d['micro_f1']:12.3f} {d['macro_f1']:8.3f} {d['exact_match']:6.3f}")
    print("(val numbers for tfidf_lr / knn_vote are optimistic: thresholds were tuned on val)")

    out = ROOT / "outputs" / "semeval_pl" / "baselines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
