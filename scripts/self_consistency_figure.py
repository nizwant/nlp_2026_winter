"""Report figure: correctness of the majority vote against self-consistency, PL and EN side by side.

    docker compose run --rm dev python scripts/self_consistency_figure.py

Reads the bin tables written by scripts/self_consistency.py
(outputs/self_consistency/<lang>/bins_val.csv, run it with --lang pl and --lang en first) and
draws one row of panels: exact match for PL and EN, then micro-F1 for PL and EN. Writes
latex/img/poc_self_consistency.pdf and a PNG preview in outputs/self_consistency/.
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from self_consistency import GRID, OUT, STYLES, TEXT, TEXT_2, run_label, runs_dir

from routing.semeval import ROOT

PANELS = [("exact_match", "pl"), ("exact_match", "en"), ("micro_f1", "pl"), ("micro_f1", "en")]
TITLES = {"exact_match": "Exact match", "micro_f1": "Micro-F1"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", default="val")
    ap.add_argument("--out", default=str(ROOT / "latex" / "img" / "poc_self_consistency.pdf"))
    args = ap.parse_args()

    tables = {lang: pd.read_csv(OUT / lang / f"bins_{args.role}.csv") for lang in ("pl", "en")}
    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(6.3, 2.05), dpi=300)
    handles = None
    for ax, (metric, lang) in zip(axes, PANELS):
        t = tables[lang][tables[lang].metric == metric]
        runs = list(dict.fromkeys(t.run))
        offsets = np.linspace(-0.8, 0.8, len(runs))
        for run, (color, marker), dx in zip(runs, STYLES, offsets):
            b = t[t.run == run].sort_values("h_min")
            config = json.loads((runs_dir(lang) / run / "config.json").read_text())
            ax.errorbar(b.h_mean + dx, b.value, yerr=[b.value - b.ci_low, b.ci_high - b.value],
                        color=color, lw=1.3, elinewidth=0.8, capsize=0, marker=marker, ms=4,
                        mec="white", mew=0.8, label=run_label(config).split("-Instruct")[0]
                        .replace("-chat-2512", ""), zorder=3)
        ax.set_title(f"{TITLES[metric]}, {lang.upper()}", loc="left", fontsize=7.5, color=TEXT, pad=3)
        top = 1.0 if metric == "exact_match" else 0.4
        ax.set_ylim(0, top * 1.04)
        ax.set_yticks(np.linspace(0, top, 5))
        ax.set_xlim(-3, None)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        handles = ax.get_legend_handles_labels()
    fig.supxlabel("Disagreement H: sum of pairwise Hamming distances between the 5 samples (0 = all identical)",
                  fontsize=7.5, color=TEXT, y=0.12)
    fig.legend(*handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.01), handlelength=2.2, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.8)
    fig.savefig(args.out, bbox_inches="tight")
    preview = OUT / "poc_self_consistency.png"
    fig.savefig(preview, bbox_inches="tight")
    print(f"wrote {args.out} and {preview}")


if __name__ == "__main__":
    main()
