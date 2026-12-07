"""Frontier reference: Claude Opus 5.5 on the 219 SemEval PL pilot paragraphs of the earlier pipeline.

    python scripts/frontier_opus.py run        # 5 calls per paragraph through the Claude Code CLI
    python scripts/frontier_opus.py analyze    # the numbers in the Phase 2 report

Inputs in data/frontier/ (from the poc-pipeline branch, where the run was made):
    prompt_p1_pl.txt        prompt P1, the same as for Bielik; [PARAGRAPH] is replaced by the text
    bielik_votes.csv        the 219 pilot paragraphs with Bielik's vote and Jaccard agreement (5 runs)
    opus_generations.jsonl  Opus answers, one line per call (labels only, no text)

`run` needs the `claude` CLI logged in. Every call is a separate `claude -p` with no tools, no settings,
an empty working directory and a one-sentence system prompt. The CLI has no temperature or seed,
so the 5 calls are independent samples. A rerun skips calls that are already in the log.

Code rewritten from the pilot pipeline. 
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from routing.semeval import label_names  # noqa: E402

DATA = ROOT / "data" / "frontier"
LOG = DATA / "opus_generations.jsonl"
LABELS = label_names("pl")
REPEATS = 5
SYSTEM_PROMPT = "Jesteś asystentem do anotacji tekstów. Wykonaj zadanie z wiadomości użytkownika."


def load_items() -> pd.DataFrame:
    """Pilot paragraphs with text and gold labels, in the order of bielik_votes.csv."""
    items = pd.read_csv(DATA / "bielik_votes.csv", dtype={"vote_bits": str})
    pl = pd.read_csv(ROOT / "data" / "sem_eval" / "pl.csv")
    pl["item_id"] = "semeval_pl:" + pl["article_id"].astype(str) + ":" + pl["paragraph_number"].astype(str)
    items = items.merge(pl, on="item_id", how="left", validate="one_to_one")
    assert items["text"].notna().all()
    items["article_id"] = items["article_id"].astype(str)
    return items


def ask(prompt: str, workdir: Path) -> dict:
    schema = {
        "type": "object",
        "properties": {label: {"type": "integer", "enum": [0, 1]} for label in LABELS},
        "required": LABELS,
        "additionalProperties": False,
    }
    command = [
        "claude", "-p", "--model", "opus", "--effort", "low", "--tools", "", "--strict-mcp-config",
        "--setting-sources", "", "--no-session-persistence", "--system-prompt", SYSTEM_PROMPT,
        "--json-schema", json.dumps(schema), "--output-format", "json",
    ]
    started = time.perf_counter()
    process = subprocess.run(command, input=prompt, capture_output=True, text=True, cwd=workdir, timeout=600)
    latency = round(time.perf_counter() - started, 3)
    try:
        out = json.loads(process.stdout)
        answer = out["structured_output"]
        labels = [int(answer[label]) for label in LABELS]
    except (json.JSONDecodeError, KeyError, TypeError):
        return {"labels": None, "error": process.stderr[-300:] or "invalid output", "latency_s": latency}
    return {
        "labels": labels,
        "error": None,
        "models": list((out.get("modelUsage") or {}).keys()),
        "output_tokens": (out.get("usage") or {}).get("output_tokens"),
        "cost_usd_list_price": out.get("total_cost_usd"),
        "latency_s": latency,
    }


def run(workers: int) -> None:
    template = (DATA / "prompt_p1_pl.txt").read_text(encoding="utf-8")
    items = load_items()
    done = set()
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["error"] is None:
                done.add((record["item_id"], record["repeat"]))
    jobs = [(item_id, text, repeat) for repeat in range(REPEATS)
            for item_id, text in zip(items["item_id"], items["text"]) if (item_id, repeat) not in done]

    workdir = ROOT / "outputs" / "frontier_empty_cwd"  # the CLI runs here, so it cannot see the repository
    workdir.mkdir(parents=True, exist_ok=True)

    def one(job: tuple[str, str, int]) -> dict:
        item_id, text, repeat = job
        prompt = template.replace("[PARAGRAPH]", text.strip())
        return {"model": "claude-opus-5-5 via Claude Code CLI", "item_id": item_id, "repeat": repeat, **ask(prompt, workdir)}

    with open(LOG, "a", encoding="utf-8") as log, ThreadPoolExecutor(workers) as pool:
        for k, record in enumerate(pool.map(one, jobs), 1):
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(f"{k}/{len(jobs)} {record['item_id']} repeat {record['repeat']} error={record['error']}")


def jaccard(runs: np.ndarray) -> float:
    """Mean Jaccard similarity of the label sets over all pairs of runs (two empty sets = 1)."""
    values = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            union = (runs[i] | runs[j]).sum()
            values.append(1.0 if union == 0 else (runs[i] & runs[j]).sum() / union)
    return float(np.mean(values))


def modal_set_frequency(runs: np.ndarray) -> float:
    """Share of runs that gave the most frequent label set."""
    _, counts = np.unique(runs, axis=0, return_counts=True)
    return counts.max() / len(runs)


def bootstrap_ci(statistic, articles: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval, resampling whole articles."""
    unique, inverse = np.unique(articles, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        drawn = rng.integers(0, len(unique), size=len(unique))
        values.append(statistic(np.concatenate([rows_of[g] for g in drawn])))
    values = np.array(values)
    values = values[~np.isnan(values)]
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def auroc(correct: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(correct, score)) if 0 < correct.sum() < len(correct) else float("nan")


def analyze() -> None:
    items = load_items()
    gold = items[LABELS].to_numpy()
    articles = items["article_id"].to_numpy()
    row = {item_id: k for k, item_id in enumerate(items["item_id"])}

    records = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
    records = [r for r in records if r["error"] is None]
    runs = np.full((len(items), REPEATS, len(LABELS)), -1)  # paragraph x call x technique
    for r in records:
        runs[row[r["item_id"]], r["repeat"]] = r["labels"]
    assert (runs >= 0).all(), "some calls are missing, finish them with `run`"
    print(f"{len(items)} paragraphs from {len(set(articles))} articles, {len(records)} calls")
    print(f"identical answers in all {REPEATS} calls: {(runs == runs[:, :1]).all(axis=(1, 2)).mean():.1%}")

    opus_vote = (2 * runs.sum(axis=1) > REPEATS).astype(int)  # per-technique majority vote
    bielik_vote = np.array([[int(c) for c in bits] for bits in items["vote_bits"]])
    systems = {"Opus 5.5 (vote of 5)": opus_vote, "Bielik-11B (vote of 5)": bielik_vote,
               "always no technique": np.zeros_like(gold)}

    print("\nquality (exact-set accuracy with 95% CI over articles)")
    gold_empty = gold.sum(axis=1) == 0
    for name, pred in systems.items():
        correct = (pred == gold).all(axis=1)
        low, high = bootstrap_ci(lambda idx: correct[idx].mean(), articles)
        tp, fp, fn = (pred & gold).sum(), (pred & (1 - gold)).sum(), ((1 - pred) & gold).sum()
        print(f"  {name:24s} exact-set {correct.mean():.3f} [{low:.2f}, {high:.2f}]  "
              f"micro-F1 {2 * tp / max(2 * tp + fp + fn, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}  "
              f"right on non-empty gold {int((correct & ~gold_empty).sum())}/{int((~gold_empty).sum())}")

    print("\nAUROC for an exactly right vote (95% CI over articles)")
    opus_correct = (opus_vote == gold).all(axis=1)
    bielik_correct = (bielik_vote == gold).all(axis=1)
    signals = [
        ("Opus", "Jaccard agreement", opus_correct, np.array([jaccard(r) for r in runs])),
        ("Opus", "modal-set frequency", opus_correct, np.array([modal_set_frequency(r) for r in runs])),
        ("Opus", "control: fewer techniques", opus_correct, -opus_vote.sum(axis=1).astype(float)),
        ("Bielik", "Jaccard agreement", bielik_correct, items["jaccard"].to_numpy()),
        ("Bielik", "control: fewer techniques", bielik_correct, -bielik_vote.sum(axis=1).astype(float)),
    ]
    for model, name, correct, score in signals:
        low, high = bootstrap_ci(lambda idx: auroc(correct[idx], score[idx]), articles)
        print(f"  {model:7s} {name:26s} {auroc(correct, score):.3f} [{low:.2f}, {high:.2f}]")

    cost = sum(r.get("cost_usd_list_price") or 0 for r in records)
    print(f"\ncost at API list price: {cost:.2f} USD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "analyze"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.workers) if args.command == "run" else analyze()
