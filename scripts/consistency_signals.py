"""Is self-consistency a usable correctness signal? Compared with trivial controls on the same data.

    docker compose run --rm dev python scripts/consistency_signals.py \
        bielik_list_t1_s5 pllum_list_t1_s5 mistral_nemo_list_t1_s5 \
        --greedy bielik_list pllum_list mistral_nemo_list \
        --perlabel bielik_perlabel pllum_perlabel mistral_nemo_perlabel
    ... --lang en                         # runs under outputs/semeval_en (default: pl)

Positional runs: sampled runs (`semeval_llm.py --samples N`, N >= 2), scored on their per-label
majority vote. For each one:

  agreement   share of paragraphs where all N samples give the same label set (RQ: are the models
              self-consistent?)
  AUROC       for exact-set correctness of the vote, with 95% bootstrap CI over paragraphs, per signal
              (higher score = more confident):
                -H              minus the sum of pairwise Hamming distances (scripts/self_consistency.py)
                Jaccard         mean pairwise Jaccard similarity of the N sets (both empty = 1),
                                the primary consistency score of the proposal
                modal set       frequency of the most common label set among the N samples
                control         minus the number of techniques in the vote (no reruns needed)
              overall, and separately on paragraphs whose gold set is empty / non-empty
              (review point 12). 0.5 is chance.
  set size    Spearman correlation of H with the number of techniques in the vote, and the AUROC
              of -H within paragraphs with an empty / a non-empty vote.
  routing     exact-set accuracy of the most confident 10/20/30% of paragraphs (ties broken at random).

--greedy: single greedy runs (T = 0) of the same models, matched by model key. Reported: their
exact-set accuracy and the AUROC and routing accuracy of the control on their own prediction,
i.e. the cheap single-run policy that consistency-based routing has to beat (H2).

--perlabel: `semeval_llm.py --method perlabel` runs (P(Yes) per technique from log-probabilities),
matched by model key. Decision-level preview: how well each per-technique score ranks gold
presence of that technique, as micro AUROC over all paragraph x technique pairs and macro AUROC
over techniques with at least 10 gold positives. Scores: vote share k/N, P(Yes), and their mean.

Writes outputs/self_consistency/<lang>/signals_<role>.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr
from self_consistency import OUT, micro_f1, runs_dir
from sklearn.metrics import roc_auc_score

from routing.semeval import ROOT, label_names, to_matrix

COVERAGES = (0.1, 0.2, 0.3)


def load_rows(run: str, role: str, lang: str) -> tuple[list[dict], dict]:
    path = runs_dir(lang) / run / f"predictions_{role}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return rows, json.loads((runs_dir(lang) / run / "config.json").read_text())


def auc(y, s) -> float:
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def auc_ci(y, s, rng, reps: int = 1000) -> list[float]:
    idx = rng.integers(0, len(y), (reps, len(y)))
    stats = [auc(y[i], s[i]) for i in idx]
    return [round(float(v), 3) for v in np.nanpercentile(stats, [2.5, 97.5])]


def accepted_accuracy(correct, score, coverage: float, rng, reps: int = 200) -> float:
    """Exact-set accuracy of the top `coverage` share by score; ties broken at random."""
    k = max(1, round(coverage * len(score)))
    accs = [correct[np.lexsort((rng.random(len(score)), -score))[:k]].mean() for _ in range(reps)]
    return round(float(np.mean(accs)), 3)


def sampled_table(rows: list[dict], labels: list[str]) -> dict[str, np.ndarray]:
    """Per paragraph: gold, vote, vote share, and the consistency scores. Unparseable rows dropped."""
    n = len(rows[0]["samples"])
    keep = [r for r in rows if all(s["valid"] for s in r["samples"])]
    gold = to_matrix([r["gold"] for r in keep], labels).astype(bool)
    share = np.zeros(gold.shape)
    h, jac, modal = [], [], []
    for i, r in enumerate(keep):
        sets = [frozenset(s["pred"]) for s in r["samples"]]
        k = to_matrix([s["pred"] for s in r["samples"]], labels).sum(0)
        share[i] = k / n
        h.append(int((k * (n - k)).sum()))
        jac.append(np.mean([len(a & b) / len(a | b) if a | b else 1.0 for a, b in combinations(sets, 2)]))
        modal.append(Counter(sets).most_common(1)[0][1] / n)
    vote = share > 0.5
    return {"ids": [r["id"] for r in keep], "gold": gold, "vote": vote, "share": share,
            "h": np.array(h), "jaccard": np.array(jac), "modal": np.array(modal),
            "n_dropped": len(rows) - len(keep), "samples": n}


def analyse_sampled(t: dict, rng) -> dict:
    gold, vote, h = t["gold"], t["vote"], t["h"]
    correct = (gold == vote).all(1)
    n_vote = vote.sum(1)
    signals = {"-H": -h.astype(float), "Jaccard": t["jaccard"], "modal set": t["modal"],
               "control (-#techniques)": -n_vote.astype(float)}
    gold_empty = ~gold.any(1)
    out = {"n": len(correct), "dropped": t["n_dropped"], "exact_accuracy": round(float(correct.mean()), 3),
           "vote_micro_f1": round(micro_f1(gold, vote), 3),
           "always_empty_accuracy": round(float(gold_empty.mean()), 3),
           # how much of "exactly correct" is a correct "no technique"
           "correct_both_empty_share": round(float(gold_empty[correct].mean()), 3),
           "agreement_all_same": round(float((h == 0).mean()), 3),
           "mean_pairwise_jaccard": round(float(t["jaccard"].mean()), 3), "auroc": {}}
    for name, s in signals.items():
        out["auroc"][name] = {
            "all": round(auc(correct, s), 3), "ci": auc_ci(correct, s, rng),
            "gold_empty": round(auc(correct[gold_empty], s[gold_empty]), 3),
            "gold_nonempty": round(auc(correct[~gold_empty], s[~gold_empty]), 3)}
    out["set_size"] = {
        "spearman_H_vs_n_vote": round(float(spearmanr(h, n_vote)[0]), 3),
        "auroc_-H_vote_empty": round(auc(correct[n_vote == 0], -h[n_vote == 0]), 3),
        "auroc_-H_vote_nonempty": round(auc(correct[n_vote > 0], -h[n_vote > 0]), 3),
        "auroc_Jaccard_vote_nonempty": round(auc(correct[n_vote > 0], t["jaccard"][n_vote > 0]), 3),
        "exact_accuracy_vote_empty": round(float(correct[n_vote == 0].mean()), 3),
        "exact_accuracy_vote_nonempty": round(float(correct[n_vote > 0].mean()), 3),
        "share_vote_empty": round(float((n_vote == 0).mean()), 3)}
    combined = -(n_vote * 1000 + h).astype(float)        # control first, -H breaks its ties
    out["routing"] = {name: {f"{c:.0%}": accepted_accuracy(correct, s, c, rng) for c in COVERAGES}
                      for name, s in {**signals, "control, then -H": combined}.items()}
    return out


def analyse_greedy(rows: list[dict], labels: list[str], rng) -> dict:
    # older runs keep pred/valid at the top level instead of in a one-element `samples` list
    answers = [r["samples"][0] if "samples" in r else r for r in rows]
    keep = [(r, a) for r, a in zip(rows, answers) if a["valid"]]
    gold = to_matrix([r["gold"] for r, _ in keep], labels).astype(bool)
    pred = to_matrix([a["pred"] for _, a in keep], labels).astype(bool)
    correct = (gold == pred).all(1)
    s = -pred.sum(1).astype(float)
    return {"n": len(keep), "exact_accuracy": round(float(correct.mean()), 3),
            "auroc_control": round(auc(correct, s), 3), "ci": auc_ci(correct, s, rng),
            "routing_control": {f"{c:.0%}": accepted_accuracy(correct, s, c, rng) for c in COVERAGES}}


def analyse_perlabel(t: dict, rows: list[dict], labels: list[str]) -> dict:
    by_id = {r["id"]: r["scores"] for r in rows}
    p_yes = np.array([[by_id[i][l] for l in labels] for i in t["ids"]])
    gold = t["gold"]
    scores = {"vote share k/N": t["share"], "P(Yes)": p_yes, "mean of both": (t["share"] + p_yes) / 2}
    supported = [j for j in range(len(labels)) if gold[:, j].sum() >= 10]
    return {name: {"micro_auroc": round(auc(gold.ravel(), s.ravel()), 3),
                   "macro_auroc": round(float(np.mean([auc(gold[:, j], s[:, j]) for j in supported])), 3),
                   "techniques": len(supported)}
            for name, s in scores.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="sampled runs under outputs/semeval_<lang>")
    ap.add_argument("--lang", default="pl")
    ap.add_argument("--greedy", nargs="*", default=[], help="greedy single runs, matched by model")
    ap.add_argument("--perlabel", nargs="*", default=[], help="perlabel runs, matched by model")
    ap.add_argument("--role", default="val")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels = label_names(args.lang)
    rng = np.random.default_rng(args.seed)
    greedy = {load_rows(r, args.role, args.lang)[1]["model"]: r for r in args.greedy}
    perlabel = {load_rows(r, args.role, args.lang)[1]["model"]: r for r in args.perlabel}
    report = {}
    for run in args.runs:
        rows, config = load_rows(run, args.role, args.lang)
        t = sampled_table(rows, labels)
        res = {"model": config["model"], "thinking": config.get("thinking", False),
               "sampling": {k: config[k] for k in ("temperature", "top_p", "top_k", "samples")},
               **analyse_sampled(t, rng)}
        if config["model"] in greedy:
            res["greedy"] = {"run": greedy[config["model"]],
                             **analyse_greedy(load_rows(greedy[config["model"]], args.role, args.lang)[0], labels, rng)}
        if config["model"] in perlabel:
            res["decision_level"] = {"run": perlabel[config["model"]],
                                     **analyse_perlabel(t, load_rows(perlabel[config["model"]], args.role, args.lang)[0],
                                                        labels)}
        report[run] = res
        print_run(run, res)

    path = OUT / args.lang / f"signals_{args.role}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")


def print_run(run: str, r: dict) -> None:
    print(f"\n=== {run}: {r['n']} paragraphs ({r['dropped']} dropped), all {r['sampling']['samples']} "
          f"samples agree on {r['agreement_all_same']:.1%}, mean pairwise Jaccard {r['mean_pairwise_jaccard']:.2f}")
    print(f"  exact-set accuracy of the vote {r['exact_accuracy']:.3f} "
          f"(always 'no technique': {r['always_empty_accuracy']:.3f})")
    print(f"  {'AUROC, exact-set correctness':30s} {'all':>6s} {'95% CI':>13s} {'gold empty':>11s} {'non-empty':>10s}")
    for name, a in r["auroc"].items():
        print(f"  {name:30s} {a['all']:6.3f} {a['ci'][0]:6.3f}-{a['ci'][1]:.3f} {a['gold_empty']:11.3f} "
              f"{a['gold_nonempty']:10.3f}")
    s = r["set_size"]
    print(f"  set size: Spearman(H, #techniques in vote) {s['spearman_H_vs_n_vote']:+.2f}; vote empty on "
          f"{s['share_vote_empty']:.0%} (exact {s['exact_accuracy_vote_empty']:.2f}) vs non-empty "
          f"(exact {s['exact_accuracy_vote_nonempty']:.2f}); AUROC of -H within empty votes "
          f"{s['auroc_-H_vote_empty']:.3f}, within non-empty {s['auroc_-H_vote_nonempty']:.3f}")
    print("  routing, exact-set accuracy of the accepted share: " + "  ".join(
        f"{name} {'/'.join(f'{v:.2f}' for v in acc.values())}" for name, acc in r["routing"].items()))
    if "greedy" in r:
        g = r["greedy"]
        print(f"  greedy single run {g['run']}: exact {g['exact_accuracy']:.3f}, AUROC of control "
              f"{g['auroc_control']:.3f} ({g['ci'][0]:.3f}-{g['ci'][1]:.3f}), routing "
              + "/".join(f"{v:.2f}" for v in g["routing_control"].values()))
    if "decision_level" in r:
        d = r["decision_level"]
        print(f"  decision level vs {d['run']}: " + "; ".join(
            f"{k} micro {v['micro_auroc']:.3f} macro {v['macro_auroc']:.3f}"
            for k, v in d.items() if k != "run"))


if __name__ == "__main__":
    main()
