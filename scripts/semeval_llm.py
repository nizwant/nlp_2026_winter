"""Prompted LLM annotation for SemEval-2023 Task 3 (PL) with vLLM.

    docker compose run --rm dev python scripts/semeval_llm.py --model gemma4_e2b --method list
    ... --method list --shots 8        # few-shot: the 8 most similar pool paragraphs (TF-IDF)
    ... --method list --thinking       # Gemma thinking mode, JSON parsed after the reasoning
    ... --method perlabel              # P(Yes) per technique, thresholds tuned on val
    ... --limit 50                     # quick test on the first 50 items of each role

Methods
  list      one request per paragraph; the model answers {"techniques": [...]}. The JSON schema is
            enforced by vLLM's structured outputs, except with --thinking.
  perlabel  one request per paragraph x technique; the probability of "Yes" comes from the token
            log-probabilities. Per-label thresholds are tuned on val and applied unchanged to dev,
            so val numbers for this method are optimistic.

  --samples N (list) draws N answers per item; the share of answers naming a technique is its
            score, thresholded per label as for perlabel. The plain majority vote is reported too.

    ... --lang en                     # English SemEval (default: pl)

Writes outputs/semeval_<lang>/<run>/: config.json (options, engine settings, git commit, package
versions, GPU, VLLM_BATCH_INVARIANT), metrics.json (scores and seconds per role) and
predictions_<role>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from routing.models import get_model, llm_kwargs, make_llm, run_environment
from routing.semeval import (
    ROOT,
    apply_thresholds,
    definitions,
    evaluate,
    label_names,
    load,
    tune_thresholds,
)

LANGUAGES = {"pl": "Polish", "en": "English"}

LIST_SYSTEM = """You annotate persuasion techniques in {language} news articles, following the SemEval-2023 Task 3 guidelines.
You get one paragraph of an article{title_note}. List every persuasion technique that the paragraph itself uses. A paragraph can use several techniques. About half of all paragraphs use none; then the answer is an empty list.

Techniques:
{definitions}

Answer with JSON only, in the form {{"techniques": ["Technique_Name", ...]}}, using the technique names exactly as written above."""

PERLABEL_SYSTEM = """You annotate persuasion techniques in {language} news articles, following the SemEval-2023 Task 3 guidelines.
You get one paragraph of an article{title_note} and one technique with its definition. Answer Yes if the paragraph itself uses that technique, otherwise No. Answer with one word: Yes or No."""


def item_text(row, title: bool) -> str:
    parts = [f"Article title: {row.title}"] if title and isinstance(row.title, str) else []
    parts.append(f"Paragraph:\n{row.text}")
    return "\n\n".join(parts)


def answer_json(labels) -> str:
    return json.dumps({"techniques": list(labels)}, ensure_ascii=False)


def parse_list(text: str, labels: list[str]) -> tuple[tuple, bool]:
    """Techniques from the last {"techniques": [...]} object in `text`; (labels, valid)."""
    matches = re.findall(r'\{[^{}]*"techniques"[^{}]*\}', text)
    if not matches:
        return (), False
    try:
        found = json.loads(matches[-1])["techniques"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return (), False
    return tuple(l for l in labels if l in set(found)), True


class Neighbours:
    """Most similar pool paragraphs by character n-gram TF-IDF cosine."""

    def __init__(self, pool):
        self.pool = pool.reset_index(drop=True)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        self.x = self.vec.fit_transform(self.pool.text)

    def __call__(self, texts, k: int) -> list[list[int]]:
        sims = (self.vec.transform(texts) @ self.x.T).toarray()
        # ascending similarity, so the most similar example sits right before the query
        return [list(np.argsort(-row)[:k][::-1]) for row in sims]


def run_list(llm, spec, items, args, labels, defs, neighbours):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    system = LIST_SYSTEM.format(
        language=LANGUAGES[args.lang],
        title_note=" (and the article title, for context)" if args.title else "",
        definitions="\n".join(f"- {l}: {defs[l]}" for l in labels))
    shots = neighbours(items.text, args.shots) if args.shots else [[] for _ in range(len(items))]
    chats = []
    for (_, row), idx in zip(items.iterrows(), shots):
        chat = [{"role": "system", "content": system}]
        for i in idx:
            ex = neighbours.pool.iloc[i]
            chat += [{"role": "user", "content": item_text(ex, args.title)},
                     {"role": "assistant", "content": answer_json(ex.labels)}]
        chats.append(chat + [{"role": "user", "content": item_text(row, args.title)}])

    schema = {"type": "object", "additionalProperties": False, "required": ["techniques"],
              "properties": {"techniques": {"type": "array", "items": {"type": "string", "enum": labels}}}}
    params = SamplingParams(
        n=args.samples, temperature=args.temperature, top_p=args.top_p, seed=args.seed,
        **({"top_k": args.top_k} if args.top_k else {}),
        max_tokens=args.max_tokens or (4096 if args.thinking else 256),
        structured_outputs=None if args.thinking else StructuredOutputsParams(json=schema),
        skip_special_tokens=not args.thinking)
    kwargs = dict(spec.chat_template_kwargs)
    if args.thinking:
        kwargs["enable_thinking"] = True
    outs = llm.chat(chats, params, use_tqdm=True, chat_template_kwargs=kwargs or None)

    rows, scores = [], np.zeros((len(items), len(labels)))
    for i, ((_, row), o) in enumerate(zip(items.iterrows(), outs)):
        samples = []
        for c in o.outputs:
            answer = c.text.split("<channel|>")[-1] if args.thinking else c.text
            pred, valid = parse_list(answer, labels)
            samples.append({"pred": list(pred), "valid": valid, "output_tokens": len(c.token_ids),
                            "finish_reason": c.finish_reason, "raw": c.text})
        # share of samples that name each technique (0/1 with a single sample)
        scores[i] = [np.mean([l in s["pred"] for s in samples]) for l in labels]
        rows.append({"id": row.id, "gold": list(row.labels), "pred": samples[0]["pred"],
                     "votes": dict(zip(labels, map(float, scores[i]))), "samples": samples})
    return rows, scores


def run_perlabel(llm, spec, items, args, labels, defs):
    from vllm import SamplingParams

    system = PERLABEL_SYSTEM.format(language=LANGUAGES[args.lang], title_note=" (and the article title, for context)" if args.title else "")
    chats = [[{"role": "system", "content": system},
              {"role": "user", "content": f"{item_text(row, args.title)}\n\nTechnique: {l}\n"
                                          f"Definition: {defs[l]}\n\nDoes this paragraph use this technique?"}]
             for _, row in items.iterrows() for l in labels]
    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    outs = llm.chat(chats, params, use_tqdm=True, chat_template_kwargs=spec.chat_template_kwargs or None)

    def p_yes(o) -> float:
        yes = no = 0.0
        for lp in o.outputs[0].logprobs[0].values():
            word = (lp.decoded_token or "").strip().lower()
            if word in ("yes", "tak"):
                yes += math.exp(lp.logprob)
            elif word in ("no", "nie"):
                no += math.exp(lp.logprob)
        return yes / (yes + no) if yes + no > 0 else 0.0

    scores = np.array([p_yes(o) for o in outs]).reshape(len(items), len(labels))
    rows = [{"id": row.id, "gold": list(row.labels), "scores": dict(zip(labels, map(float, s)))}
            for (_, row), s in zip(items.iterrows(), scores)]
    return rows, scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemma4_e2b")
    ap.add_argument("--lang", choices=list(LANGUAGES), default="pl")
    ap.add_argument("--method", choices=["list", "perlabel"], default="list")
    ap.add_argument("--shots", type=int, default=0, help="few-shot examples per item (list method)")
    ap.add_argument("--title", action=argparse.BooleanOptionalAction, default=True,
                    help="give the article title as context (default: on)")
    ap.add_argument("--thinking", action="store_true", help="enable the model's reasoning mode (Gemma)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (replicate batches: 1, 2)")
    ap.add_argument("--samples", type=int, default=1,
                    help="samples per item (list method); >1: vote share is the score, thresholds tuned on val")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--roles", nargs="+", default=["val", "dev"])
    ap.add_argument("--limit", type=int, default=None, help="first N items per role (quick tests)")
    ap.add_argument("--name", default=None, help="run name (default: built from the options)")
    args = ap.parse_args()

    df, labels, defs = load(args.lang), label_names(args.lang), definitions()
    spec = get_model(args.model)
    name = args.name or "_".join(filter(None, [
        args.model, args.method, f"k{args.shots}" if args.shots else None,
        "think" if args.thinking else None, None if args.title else "notitle",
        f"t{args.temperature:g}" if args.temperature else None,
        f"s{args.samples}" if args.samples > 1 else None,
        f"seed{args.seed}" if args.seed else None,
        f"n{args.limit}" if args.limit else None]))
    out_dir = ROOT / "outputs" / f"semeval_{args.lang}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = {k: v for k, v in llm_kwargs(spec, max_model_len=args.max_model_len).items()
              if k not in ("model", "revision", "tokenizer_revision")}
    (out_dir / "config.json").write_text(json.dumps(
        {**vars(args), "repo": spec.repo, "revision": spec.revision, "engine": engine,
         "environment": run_environment()}, indent=2) + "\n")

    llm = make_llm(spec, max_model_len=args.max_model_len)
    neighbours = Neighbours(df[df.role == "pool"]) if args.shots else None

    results, scores, metrics = {}, {}, {}
    for role in args.roles:
        items = df[df.role == role]
        items = items.head(args.limit) if args.limit else items
        t0 = time.perf_counter()
        if args.method == "list":
            rows, s = run_list(llm, spec, items, args, labels, defs, neighbours)
        else:
            rows, s = run_perlabel(llm, spec, items, args, labels, defs)
        results[role], scores[role] = (rows, items), s
        metrics[role] = {"seconds": round(time.perf_counter() - t0, 1)}

    if args.method == "list" and args.samples > 1:
        for role, (rows, items) in results.items():
            majority = apply_thresholds(scores[role], np.full(len(labels), 0.5), labels)
            metrics[role]["majority_vote"] = {k: v for k, v in evaluate(items.labels, majority, labels).items()
                                              if k != "per_label"}
    if args.method == "perlabel" or args.samples > 1:
        tune_role = "val" if "val" in scores else args.roles[0]
        thresholds = tune_thresholds(scores[tune_role], results[tune_role][1].labels, labels)
        metrics["thresholds"] = dict(zip(labels, map(float, thresholds)))
        for role, (rows, _) in results.items():
            for row, pred in zip(rows, apply_thresholds(scores[role], thresholds, labels)):
                row["pred"] = list(pred)

    for role, (rows, items) in results.items():
        metrics[role].update(evaluate(items.labels, [tuple(r["pred"]) for r in rows], labels))
        if args.method == "list":
            samples = [s for r in rows for s in r["samples"]]
            metrics[role]["invalid"] = sum(not s["valid"] for s in samples)
            metrics[role]["truncated"] = sum(s["finish_reason"] == "length" for s in samples)
            metrics[role]["output_tokens_mean"] = round(float(np.mean([s["output_tokens"] for s in samples])), 1)
        with open(out_dir / f"predictions_{role}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"\n{name}")
    for role in args.roles:
        m = metrics[role]
        extra = (f", invalid {m['invalid']}, truncated {m['truncated']}, "
                 f"{m['output_tokens_mean']} output tok/item") if "invalid" in m else ""
        print(f"  {role}: micro-F1 {m['micro_f1']:.3f} (P {m['micro_precision']:.3f}, R {m['micro_recall']:.3f}), "
              f"macro-F1 {m['macro_f1']:.3f}, exact {m['exact_match']:.3f}, "
              f"labels/item {m['predicted_labels_per_item']:.2f} (gold {m['gold_labels_per_item']:.2f}), "
              f"{m['seconds']:.0f} s{extra}")
        if "majority_vote" in m:
            mv = m["majority_vote"]
            print(f"        majority vote (no tuning): micro-F1 {mv['micro_f1']:.3f} "
                  f"(P {mv['micro_precision']:.3f}, R {mv['micro_recall']:.3f}), macro-F1 {mv['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
