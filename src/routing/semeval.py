"""SemEval-2023 Task 3, subtask 3 (persuasion techniques, paragraph level): data, splits, metrics.

Roles (fixed by seed, whole articles only):
    pool  train articles used as few-shot / retrieval examples and to fit classical baselines
    val   train articles held out for choosing prompts, methods and thresholds
    dev   the official dev split, held out as the test set; evaluate finished methods only

The official metric is micro-F1 over the technique labels. Exact-set accuracy is reported too, but
about 47% of paragraphs have no technique, so predicting nothing already scores ~0.47 on it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "sem_eval"
META_COLUMNS = ["article_id", "paragraph_number", "original_set", "text"]


def load(lang: str = "pl", val_frac: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """One row per paragraph: id, article_id, paragraph_number, role, text, title, labels (tuple)."""
    df = pd.read_csv(DATA / f"{lang}.csv")
    labels = label_names(lang)
    df["labels"] = [tuple(l for l in labels if row[l] == 1) for _, row in df[labels].iterrows()]
    df["id"] = df.article_id.astype(str) + "_" + df.paragraph_number.astype(str)

    train_articles = np.array(sorted(df.loc[df.original_set == "train", "article_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(train_articles)
    val_articles = set(train_articles[: round(val_frac * len(train_articles))])
    df["role"] = np.where(df.original_set == "dev", "dev",
                          np.where(df.article_id.isin(val_articles), "val", "pool"))

    # Paragraph 1 is the article title (183 of 194 articles have it).
    titles = df[df.paragraph_number == 1].set_index("article_id").text
    df["title"] = df.article_id.map(titles)
    df.loc[df.paragraph_number == 1, "title"] = None
    return df[["id", "article_id", "paragraph_number", "role", "text", "title", "labels"]].reset_index(drop=True)


def label_names(lang: str = "pl") -> list[str]:
    """Techniques annotated in this language, in data-column order.

    Polish uses all 23. English uses 19: Questioning_the_Reputation, Appeal_to_Values,
    Consequential_Oversimplification and Appeal_to_Time have no positive in the English data,
    so they are left out (a prompt that offered them could only produce false positives).
    """
    df = pd.read_csv(DATA / f"{lang}.csv")
    return [c for c in df.columns if c not in META_COLUMNS and df[c].sum() > 0]


def definitions() -> dict[str, str]:
    """Official English definitions, in the order of the data columns."""
    with open(DATA / "task3_def.csv", newline="") as f:
        return {name: text.replace("\\,", ",").strip() for name, text in csv.reader(f)}


def to_matrix(label_sets, labels: list[str]) -> np.ndarray:
    index = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(label_sets), len(labels)), dtype=int)
    for row, ls in enumerate(label_sets):
        for l in ls:
            m[row, index[l]] = 1
    return m


def evaluate(gold, pred, labels: list[str]) -> dict:
    """Micro/macro F1 (official: micro), exact-set accuracy, and per-label F1 with support.

    Macro-F1 averages over the labels that occur in `gold`, so labels absent from a split do
    not count as zeros.
    """
    y, p = to_matrix(gold, labels), to_matrix(pred, labels)
    present = y.sum(0) > 0
    per_label = f1_score(y, p, average=None, zero_division=0)
    return {
        "n": len(gold),
        "micro_f1": round(float(f1_score(y, p, average="micro", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(y, p, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(y, p, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(per_label[present].mean()), 4),
        "exact_match": round(float((y == p).all(1).mean()), 4),
        "predicted_labels_per_item": round(float(p.sum(1).mean()), 3),
        "gold_labels_per_item": round(float(y.sum(1).mean()), 3),
        "per_label": {l: {"f1": round(float(f), 3), "support": int(s), "predicted": int(n)}
                      for l, f, s, n in zip(labels, per_label, y.sum(0), p.sum(0))},
    }


def tune_thresholds(scores: np.ndarray, gold, labels: list[str], min_support: int = 10,
                    passes: int = 2) -> np.ndarray:
    """Per-label thresholds on [n, L] scores that maximise micro-F1 on `gold`.

    One global threshold maximises micro-F1 first. Then, for labels with at least `min_support`
    gold positives, coordinate ascent: each label's threshold is set to the value that maximises
    the overall micro-F1 with the others held fixed. (Maximising each label's own F1 instead
    does not maximise micro-F1 and can end below the global threshold.) Labels with fewer
    positives keep the global threshold; there is too little to tune on.
    """
    y = to_matrix(gold, labels)
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(scores, np.linspace(0, 1, 201))]))

    def micro_f1(tp, fp, fn):
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    # tp/fp/fn of every label at every grid threshold, so each step is a cheap lookup
    pred = scores[None, :, :] >= grid[:, None, None]                      # [G, n, L]
    tp = (pred & (y == 1)).sum(1)                                         # [G, L]
    fp = (pred & (y == 0)).sum(1)
    fn = (~pred & (y == 1)).sum(1)

    g = int(np.argmax([micro_f1(tp[i].sum(), fp[i].sum(), fn[i].sum()) for i in range(len(grid))]))
    choice = np.full(len(labels), g)
    tunable = [j for j in range(len(labels)) if y[:, j].sum() >= min_support]
    for _ in range(passes):
        for j in tunable:
            rest = np.ones(len(labels), bool)
            rest[j] = False
            base = [tp[choice[rest], np.flatnonzero(rest)].sum(), fp[choice[rest], np.flatnonzero(rest)].sum(),
                    fn[choice[rest], np.flatnonzero(rest)].sum()]
            f = micro_f1(base[0] + tp[:, j], base[1] + fp[:, j], base[2] + fn[:, j])
            choice[j] = int(np.argmax(f))
    return grid[choice]


def apply_thresholds(scores: np.ndarray, thresholds: np.ndarray, labels: list[str]) -> list[tuple]:
    return [tuple(l for l, s, t in zip(labels, row, thresholds) if s >= t) for row in scores]
