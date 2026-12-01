"""Self-consistency against correctness on SemEval-2023 Task 3 (PL).

    docker compose run --rm dev python scripts/self_consistency.py \
        bielik_list_t1_s5 gemma4_e2b_list_t1_s5 gemma4_e2b_list_think_t1_s5
    ... --metrics exact_match jaccard     # only these y-axes (default: all of them)
    ... --lang en                         # runs under outputs/semeval_en (default: pl)

Reads outputs/semeval_<lang>/<run>/predictions_<role>.jsonl written by `semeval_llm.py --samples N`
(each row keeps all N parsed answers). For every paragraph:

  H     sum of the Hamming distances between the label vectors of all C(N, 2) pairs of samples.
        A label that k of the N samples name adds k * (N - k), so H = 0 when all samples agree;
        with N = 5 a label adds 0, 4 or 6, and H takes only even values.
  vote  per-label majority vote: a label is predicted when more than half of the samples name it.

Paragraphs with any unparseable sample are left out and counted (the proposal sends them to a
human). Bins, per run: H = 0 alone, then the paragraphs with H > 0 in --bins quantile bins of
about equal size (an H = 0 group smaller than --min-zero joins the quantile bins). Each metric (see METRICS) is computed per bin on the vote, with a 95% percentile
bootstrap CI over paragraphs. The pooled micro-* metrics ignore paragraphs where gold and vote are
both empty; the per-paragraph metrics count such a paragraph as fully correct.

Writes to outputs/self_consistency/<lang>/: <role>_<metric>.png/.pdf (one plot per metric),
<role>_all.png/.pdf (all metrics side by side) and bins_<role>.csv (one row per run x bin x metric).
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from routing.models import get_model
from routing.semeval import ROOT, label_names, to_matrix

OUT = ROOT / "outputs" / "self_consistency"


def runs_dir(lang: str):
    return ROOT / "outputs" / f"semeval_{lang}"

# Categorical slots 1-3 of the dataviz reference palette (valid for all pairs, light surface),
# each with its own marker so identity does not rest on colour alone.
STYLES = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^")]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


# --- metrics on boolean [n, L] arrays: gold and majority vote --------------------------------

def _counts(g, p):
    return (g & p).sum(), (p & ~g).sum(), (g & ~p).sum()


def micro_f1(g, p) -> float:
    tp, fp, fn = _counts(g, p)
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")


def micro_precision(g, p) -> float:
    tp, fp, _ = _counts(g, p)
    return tp / (tp + fp) if tp + fp else float("nan")


def micro_recall(g, p) -> float:
    tp, _, fn = _counts(g, p)
    return tp / (tp + fn) if tp + fn else float("nan")


def exact_match(g, p) -> float:
    return float((g == p).all(1).mean())


def jaccard(g, p) -> float:
    inter, union = (g & p).sum(1), (g | p).sum(1)
    return float(np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean())


def samples_f1(g, p) -> float:
    inter, size = (g & p).sum(1), g.sum(1) + p.sum(1)
    return float(np.where(size > 0, 2 * inter / np.maximum(size, 1), 1.0).mean())


def presence_accuracy(g, p) -> float:
    return float((g.any(1) == p.any(1)).mean())


# key: (axis / panel title, short name for the legend, function)
METRICS: dict[str, tuple[str, str, Callable]] = {
    "micro_f1": ("Micro-F1", "micro-F1", micro_f1),
    "micro_precision": ("Micro-precision", "precision", micro_precision),
    "micro_recall": ("Micro-recall", "recall", micro_recall),
    "exact_match": ("Exact match (vote = gold set)", "exact match", exact_match),
    "jaccard": ("Mean Jaccard per paragraph (both empty = 1)", "Jaccard", jaccard),
    "samples_f1": ("Mean F1 per paragraph (both empty = 1)", "F1/paragraph", samples_f1),
    "presence_accuracy": ("Accuracy of 'any technique?'", "presence acc.", presence_accuracy),
}


# --- data -------------------------------------------------------------------------------------

def paragraph_table(run: str, role: str, labels: list[str], lang: str) -> tuple[pd.DataFrame, dict]:
    """One row per paragraph: H, number of valid samples, gold and vote label vectors."""
    path = runs_dir(lang) / run / f"predictions_{role}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    n = {len(r["samples"]) for r in rows}
    if len(n) != 1:
        raise ValueError(f"{run}: paragraphs have different sample counts {sorted(n)}")
    n = n.pop()
    if n < 2:
        raise ValueError(f"{run}: needs at least 2 samples per paragraph, has {n}")

    out = []
    for r in rows:
        samples = to_matrix([s["pred"] for s in r["samples"]], labels)   # [N, L]
        k = samples.sum(0)                                                  # samples naming each label
        out.append({"id": r["id"], "h": int((k * (n - k)).sum()),
                    "valid": sum(s["valid"] for s in r["samples"]),
                    "gold": to_matrix([r["gold"]], labels)[0], "vote": (k > n / 2).astype(int)})
    config = json.loads((runs_dir(lang) / run / "config.json").read_text())
    return pd.DataFrame(out), {"samples": n, **config}


def arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return np.stack(df.gold).astype(bool), np.stack(df.vote).astype(bool)


def assign_bins(h: pd.Series, q: int, min_zero: int) -> pd.Series:
    """'0' for H = 0, then quantile bins of the H > 0 paragraphs, labelled by their H range.

    With fewer than `min_zero` paragraphs at H = 0, they join the quantile bins instead.
    """
    out = pd.Series("0", index=h.index, dtype=object)
    pos = h[h > 0] if (h == 0).sum() >= min_zero else h
    if len(pos):
        codes = pd.qcut(pos, q, labels=False, duplicates="drop")
        for c in sorted(codes.unique()):
            members = pos[codes == c]
            out[members.index] = f"{members.min()}-{members.max()}"
    return out


def bootstrap_ci(fn: Callable, g, p, reps: int, rng) -> tuple[float, float]:
    stats = [fn(g[i], p[i]) for i in rng.integers(0, len(g), (reps, len(g)))]
    if np.isnan(stats).all():          # e.g. precision of a bin where nothing is predicted
        return float("nan"), float("nan")
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def bin_table(df: pd.DataFrame, metrics: list[str], q: int, min_zero: int, reps: int,
              seed: int) -> pd.DataFrame:
    """Long format: one row per bin x metric."""
    rng = np.random.default_rng(seed)
    df = df.assign(bin=assign_bins(df.h, q, min_zero))
    rows = []
    for name, grp in df.groupby("bin", sort=False):
        g, p = arrays(grp)
        info = {"bin": name, "h_min": int(grp.h.min()), "h_max": int(grp.h.max()),
                "h_mean": round(float(grp.h.mean()), 2), "n": len(grp),
                "both_empty": int((~g.any(1) & ~p.any(1)).sum())}
        for m in metrics:
            fn = METRICS[m][2]
            lo, hi = bootstrap_ci(fn, g, p, reps, rng)
            rows.append({**info, "metric": m, "value": round(fn(g, p), 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    return pd.DataFrame(rows).sort_values(["metric", "h_min"], ignore_index=True)


# --- plots ------------------------------------------------------------------------------------

def run_label(config: dict) -> str:
    name = get_model(config["model"]).served_name
    return f"{name}, thinking" if config.get("thinking") else name


def style_axes(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(left=-2)


def draw(ax, results: list[dict], metric: str, legend_values: bool) -> None:
    """One line per run: the metric per bin, at the bin's mean H, with its CI."""
    # nudge the series apart sideways so error bars that share an x (H = 0) stay readable
    offsets = np.linspace(-0.6, 0.6, len(results)) if len(results) > 1 else [0.0]
    short = METRICS[metric][1]
    for res, (color, marker), dx in zip(results, STYLES, offsets):
        b = res["bins"][res["bins"].metric == metric]
        y = b.value
        share = res["agree_share"]
        share = "<1%" if 0 < share < 0.005 else f"{share:.0%}"
        label = f"{res['label']}  ·  all {res['samples']} agree on {share}"
        if legend_values:
            label += f"  ·  {short} {res['overall'][metric]:.2f}"
        ax.errorbar(b.h_mean + dx, y, yerr=[y - b.ci_low, b.ci_high - y], color=color, lw=2,
                    elinewidth=1.2, capsize=0, marker=marker, ms=7, mec="white", mew=1.5,
                    label=label, zorder=3)
    top = max(r["bins"][r["bins"].metric == metric].ci_high.max() for r in results)
    ax.set_ylim(0, min(1.0, np.ceil((top + 0.05) * 10) / 10))
    style_axes(ax)


def footnote(results: list[dict]) -> str:
    sampling = {(r["temperature"], r["top_p"], r["top_k"]) for r in results}
    t, p, k = next(iter(sampling))
    note = ("Bins: H = 0 (if at least 20 paragraphs), then quantiles. Error bars: 95% bootstrap CI. "
            + (f"T={t:g}, top-p {p:g}, top-k {k}." if len(sampling) == 1
               else "Sampling settings differ between runs."))
    left_out = [f"{r['label']} {r['n_invalid']}" for r in results if r["n_invalid"]]
    if left_out:
        note += "\nParagraphs left out (an unparseable sample): " + ", ".join(left_out) + "."
    return note


def x_label(results: list[dict]) -> str:
    return (f"Sum of pairwise Hamming distances between the {results[0]['samples']} samples"
            "  (0 = all identical)")


def title(results: list[dict], role: str) -> str:
    return (f"Self-consistency vs correctness · SemEval-2023 Task 3 {results[0]['lang'].upper()}, {role} "
            f"({results[0]['n_total']} paragraphs)")


def save(fig, stem) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}")
    plt.close(fig)


def plot_one(results: list[dict], metric: str, role: str, stem) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    draw(ax, results, metric, legend_values=True)
    ax.set_xlabel(x_label(results))
    ax.set_ylabel(textwrap.fill(METRICS[metric][0], 28))
    ax.set_title(title(results, role), loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, loc="best", fontsize=8.5, handlelength=2.5,
              title="Majority vote of", title_fontsize=8.5, alignment="left")
    note = footnote(results)
    fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT_2, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.03 + 0.03 * note.count("\n"), 1, 1))
    save(fig, stem)


def plot_grid(results: list[dict], metrics: list[str], role: str, stem) -> None:
    """Small multiples: one panel per metric, each on its own y-scale; the legend takes a slot."""
    cols = 4
    rows = -(-(len(metrics) + 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows + 0.9), dpi=170,
                             squeeze=False)
    flat = axes.ravel()
    for ax, m in zip(flat, metrics):
        draw(ax, results, m, legend_values=False)
        ax.set_title(METRICS[m][0], loc="left", fontsize=10, color=TEXT)
    handles, labels = flat[0].get_legend_handles_labels()
    for ax in flat[len(metrics):]:
        ax.axis("off")
    flat[len(metrics)].legend(handles, labels, frameon=False, loc="center left", fontsize=9,
                              handlelength=2.5, title="Majority vote of", title_fontsize=9,
                              alignment="left")
    fig.suptitle(title(results, role), x=0.01, ha="left", fontsize=12, color=TEXT)
    note = footnote(results)
    foot = 0.025 + 0.02 * note.count("\n")          # figure height taken by the footnote
    fig.supxlabel(x_label(results), fontsize=10, color=TEXT, y=foot + 0.01, va="bottom")
    fig.text(0.01, 0.005, note, fontsize=8, color=TEXT_2, va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, foot + 0.04, 1, 1))
    save(fig, stem)


# --- main -------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories under outputs/semeval_<lang>")
    ap.add_argument("--lang", default="pl")
    ap.add_argument("--role", default="val")
    ap.add_argument("--metrics", nargs="+", choices=list(METRICS), default=list(METRICS))
    ap.add_argument("--bins", type=int, default=5, help="quantile bins for H > 0 (default 5)")
    ap.add_argument("--min-zero", type=int, default=20,
                    help="smallest H = 0 group shown on its own; smaller ones join the quantile bins")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if len(args.runs) > len(STYLES):
        ap.error(f"at most {len(STYLES)} runs per plot (colour-safe series limit)")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT})
    labels = label_names(args.lang)
    out = OUT / args.lang
    out.mkdir(parents=True, exist_ok=True)
    results, ids = [], None
    for run in args.runs:
        df, config = paragraph_table(run, args.role, labels, args.lang)
        if ids is not None and set(df.id) != ids:
            raise ValueError(f"{run}: different paragraphs than {args.runs[0]}")
        ids = set(df.id)
        n_total = len(df)
        df = df[df.valid == config["samples"]]
        g, p = arrays(df)
        res = {"run": run, "label": run_label(config), "n_total": n_total, "lang": args.lang,
               "n_invalid": n_total - len(df), "agree_share": float((df.h == 0).mean()),
               "overall": {m: METRICS[m][2](g, p) for m in args.metrics},
               "bins": bin_table(df, args.metrics, args.bins, args.min_zero, args.bootstrap, args.seed),
               **{k: config[k] for k in ("samples", "temperature", "top_p", "top_k")}}
        results.append(res)

        print(f"\n{run}  ({res['label']}): {len(df)} of {n_total} paragraphs, "
              f"{res['n_invalid']} left out (unparseable sample); all samples agree on "
              f"{res['agree_share']:.1%}")
        wide = res["bins"].pivot_table(index=["h_min", "bin", "n", "both_empty"], columns="metric",
                                       values="value")[args.metrics]
        overall = pd.DataFrame([res["overall"]], index=pd.MultiIndex.from_tuples(
            [("", "all", len(df), "")], names=wide.index.names))
        print(pd.concat([wide, overall]).droplevel("h_min").round(3).to_string())

    stem = out / args.role
    for m in args.metrics:
        plot_one(results, m, args.role, f"{stem}_{m}")
    if len(args.metrics) > 1:
        plot_grid(results, args.metrics, args.role, f"{stem}_all")
    table = pd.concat([r["bins"].assign(run=r["run"]) for r in results])
    table[["run", *table.columns.drop("run")]].to_csv(out / f"bins_{args.role}.csv", index=False)
    print(f"\nwrote {len(args.metrics)} plots {stem}_<metric>.png/.pdf"
          + (f", {stem}_all.png/.pdf" if len(args.metrics) > 1 else "")
          + f", {out / f'bins_{args.role}.csv'}")


if __name__ == "__main__":
    main()
