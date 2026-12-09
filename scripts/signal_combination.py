"""Does agreement add anything to cheaper signals? (RQ5)

    docker compose run --rm dev python scripts/signal_combination.py bielik pllum mistral_nemo
    ... --lang en                         # runs under outputs/semeval_en (default: pl)

For each model key, three runs of the same validation paragraphs are read:
  <model>_list_t1_s5   five samples, per-technique majority vote, agreement (semeval_llm.py --samples 5)
  <model>_perlabel     P(Yes) per technique from token log-probabilities (semeval_llm.py --method perlabel)
  <model>_list         one greedy answer, for the single-run policy
The official dev split is not read.

Target: exact-set correctness of the five-sample vote, as in consistency_signals.py. Signals per
paragraph (higher = more confident):
  control      minus the number of techniques in the vote (free)
  length       minus log(1 + words in the paragraph)
  token prob   log P(vote set is exactly right): the sum over techniques of log P(Yes) for the voted
               techniques and log(1 - P(Yes)) for the others
  -H           agreement: minus the sum of pairwise Hamming distances (self_consistency.py)
  Jaccard, modal set   the other agreement scores of consistency_signals.py

Logistic regressions (standardised features, L2, C = 1) on
  free                control, length (nothing beyond the answer itself)
  free + -H           the same plus agreement
  cheap               control, length, token prob (no reruns, but one request per technique)
  cheap + -H          the same plus agreement
  cheap + agreement   the same plus -H, Jaccard and modal-set frequency
Their scores are out-of-fold: 5-fold cross-validation grouped by article, so no paragraph is scored
by a model fitted on its own article. Reported: AUROC on all paragraphs and on those whose gold set is
not empty; the AUROC gain from adding agreement, with a paired 95% bootstrap interval over articles;
the AUROC gain of the control over -H alone, with the same kind of interval (its own generator, so
adding it left every other number unchanged);
exact-set accuracy of the 20% most confident paragraphs (ties broken at random).

Controls (review point 26): random scores, and -H shuffled across paragraphs.

Single-run policy (Q&A question 16): the greedy answer, ranked by its own token probability (same
formula, greedy set in place of the vote) and by the control, against the five-run vote ranked by -H.

Writes outputs/self_consistency/<lang>/combination_<role>.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from consistency_signals import accepted_accuracy, auc, load_rows, sampled_table
from self_consistency import OUT
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from routing.semeval import ROOT, label_names, load, to_matrix

EPS = 1e-6
COVERAGE = 0.2
FOLDS = 5


def log_p_set(pred: np.ndarray, p_yes: np.ndarray) -> np.ndarray:
    """log P(this label set is exactly right) from per-technique P(Yes), treating techniques as independent."""
    p = np.clip(p_yes, EPS, 1 - EPS)
    return np.where(pred, np.log(p), np.log(1 - p)).sum(1)


def out_of_fold(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    scores = np.zeros(len(y))
    for train, test in GroupKFold(FOLDS).split(x, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        model.fit(x[train], y[train])
        scores[test] = model.predict_proba(x[test])[:, 1]
    return scores


def delta_ci(y, a, b, groups, rng, reps: int = 1000) -> list[float]:
    """95% interval of AUROC(b) - AUROC(a), resampling whole articles (paired)."""
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    deltas = []
    for _ in range(reps):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
        deltas.append(auc(y[idx], b[idx]) - auc(y[idx], a[idx]))
    return [round(float(v), 3) for v in np.nanpercentile(deltas, [2.5, 97.5])]


def greedy_policy(rows: list[dict], p_by_id: dict, labels: list[str], rng) -> dict:
    answers = [r["samples"][0] if "samples" in r else r for r in rows]
    keep = [(r, a) for r, a in zip(rows, answers) if a["valid"] and r["id"] in p_by_id]
    gold = to_matrix([r["gold"] for r, _ in keep], labels).astype(bool)
    pred = to_matrix([a["pred"] for _, a in keep], labels).astype(bool)
    p_yes = np.array([[p_by_id[r["id"]][l] for l in labels] for r, _ in keep])
    correct = (gold == pred).all(1)
    signals = {"token prob": log_p_set(pred, p_yes), "control": -pred.sum(1).astype(float)}
    return {"n": len(keep), "exact_accuracy": round(float(correct.mean()), 3),
            **{name: {"auroc": round(auc(correct, s), 3),
                      "accepted_20": accepted_accuracy(correct, s, COVERAGE, rng)}
               for name, s in signals.items()}}


def analyse(model: str, lang: str, role: str, texts: dict, articles: dict, rng, seed: int = 0) -> dict:
    labels = label_names(lang)
    rows, _ = load_rows(f"{model}_list_t1_s5", role, lang)
    t = sampled_table(rows, labels)
    p_by_id = {r["id"]: r["scores"] for r in load_rows(f"{model}_perlabel", role, lang)[0]}
    p_yes = np.array([[p_by_id[i][l] for l in labels] for i in t["ids"]])

    y = (t["gold"] == t["vote"]).all(1)
    gold_nonempty = t["gold"].any(1)
    groups = np.array([articles[i] for i in t["ids"]])
    words = np.array([len(texts[i].split()) for i in t["ids"]])
    single = {
        "control": -t["vote"].sum(1).astype(float),
        "length": -np.log1p(words),
        "token prob": log_p_set(t["vote"], p_yes),
        "-H": -t["h"].astype(float),
        "Jaccard": t["jaccard"],
        "modal set": t["modal"],
    }
    free = np.column_stack([single[k] for k in ("control", "length")])
    cheap = np.column_stack([single[k] for k in ("control", "length", "token prob")])
    combos = {
        "LR free": out_of_fold(free, y, groups),
        "LR free + -H": out_of_fold(np.column_stack([free, single["-H"]]), y, groups),
        "LR cheap": out_of_fold(cheap, y, groups),
        "LR cheap + -H": out_of_fold(np.column_stack([cheap, single["-H"]]), y, groups),
        "LR cheap + agreement": out_of_fold(
            np.column_stack([cheap, single["-H"], single["Jaccard"], single["modal set"]]), y, groups),
    }
    controls = {"random": rng.random(len(y)), "-H shuffled": rng.permutation(single["-H"])}

    scores = {**single, **combos, **controls}
    out = {"n": len(y), "articles": len(np.unique(groups)), "exact_accuracy": round(float(y.mean()), 3),
           "token_prob_missing": int(sum(not any(p_by_id[i].values()) for i in t["ids"])),
           "auroc": {name: {"all": round(auc(y, s), 3),
                            "gold_nonempty": round(auc(y[gold_nonempty], s[gold_nonempty]), 3)}
                     for name, s in scores.items()},
           "accepted_20": {name: accepted_accuracy(y, s, COVERAGE, rng) for name, s in scores.items()}}
    out["gain_from_agreement"] = {
        f"{name} over {base}": {"delta_auroc": round(auc(y, combos[name]) - auc(y, combos[base]), 3),
                                "ci": delta_ci(y, combos[base], combos[name], groups, rng)}
        for base, name in (("LR free", "LR free + -H"), ("LR cheap", "LR cheap + -H"),
                           ("LR cheap", "LR cheap + agreement"))}
    out["gain_over_-H"] = {
        "delta_auroc": round(auc(y, combos["LR cheap"]) - auc(y, single["-H"]), 3),
        "ci": delta_ci(y, single["-H"], combos["LR cheap"], groups, rng)}
    out["single_run"] = greedy_policy(load_rows(f"{model}_list", role, lang)[0], p_by_id, labels, rng)
    out["control_over_-H"] = {
        "delta_auroc": round(auc(y, single["control"]) - auc(y, single["-H"]), 3),
        "ci": delta_ci(y, single["-H"], single["control"], groups, np.random.default_rng(seed))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="model keys, e.g. bielik pllum mistral_nemo")
    ap.add_argument("--lang", default="pl")
    ap.add_argument("--role", default="val")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load(args.lang)
    texts, articles = dict(zip(df.id, df.text)), dict(zip(df.id, df.article_id))
    rng = np.random.default_rng(args.seed)
    report = {m: analyse(m, args.lang, args.role, texts, articles, rng, args.seed) for m in args.models}
    for m, r in report.items():
        print_model(m, r)

    path = OUT / args.lang / f"combination_{args.role}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")


def print_model(model: str, r: dict) -> None:
    print(f"\n=== {model}: {r['n']} paragraphs, {r['articles']} articles, vote exact {r['exact_accuracy']:.3f}"
          f" (token prob all-zero rows: {r['token_prob_missing']})")
    print(f"  {'score':22s} {'AUROC':>6s} {'non-empty':>10s} {'acc@20%':>8s}")
    for name, a in r["auroc"].items():
        print(f"  {name:22s} {a['all']:6.3f} {a['gold_nonempty']:10.3f} {r['accepted_20'][name]:8.3f}")
    for name, g in r["gain_from_agreement"].items():
        print(f"  gain {name}: {g['delta_auroc']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
    g = r["gain_over_-H"]
    print(f"  LR cheap over -H alone: {g['delta_auroc']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
    g = r["control_over_-H"]
    print(f"  control over -H alone: {g['delta_auroc']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
    s = r["single_run"]
    print(f"  single greedy run (n={s['n']}, exact {s['exact_accuracy']:.3f}): "
          f"token prob AUROC {s['token prob']['auroc']:.3f} acc@20% {s['token prob']['accepted_20']:.3f}; "
          f"control AUROC {s['control']['auroc']:.3f} acc@20% {s['control']['accepted_20']:.3f}")


if __name__ == "__main__":
    main()
