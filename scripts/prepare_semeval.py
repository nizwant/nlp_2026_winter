"""Build data/sem_eval/en.csv and pl.csv from the official SemEval-2023 Task 3 files (CPU, seconds).

    python scripts/prepare_semeval.py

Expects, for en and pl, the organisers' train and dev files of subtask 3 in data/sem_eval/<lang>/:
train-labels-subtask-3.txt, train-labels-subtask-3.template, dev-labels-subtask-3.txt and
dev-labels-subtask-3.template (README, "Data").

Each output row has article_id, paragraph_number, original_set, text and one 0/1 column per technique
in task3_def.csv; a paragraph without techniques has zeros in all label columns. Some Polish
training template rows are concatenated without a newline. Their boundaries are recovered from the
article and paragraph ids that the labels file has and the template lacks, and the join is checked
for missing or duplicate rows.

Needs only pandas; the routing package does not have to be installed.
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEM_EVAL = ROOT / "data" / "sem_eval"
TECHNIQUES = pd.read_csv(SEM_EVAL / "task3_def.csv", header=None)[0].tolist()
KEYS = ["article_id", "paragraph_number"]


def load_semeval_split(language: str, original_set: str) -> pd.DataFrame:
    base = SEM_EVAL / language / f"{original_set}-labels-subtask-3"
    with base.with_suffix(".txt").open(encoding="utf-8") as source:
        label_rows = [line.rstrip("\r\n").split("\t", 2) for line in source if line.strip()]
    label_rows = [row + [""] * (3 - len(row)) for row in label_rows]
    labels = pd.DataFrame(label_rows, columns=[*KEYS, "labels"])
    if labels.duplicated(KEYS).any():
        raise ValueError(f"{language}/{original_set}: duplicate label keys")

    with base.with_suffix(".template").open(encoding="utf-8") as source:
        text_rows = [line.rstrip("\r\n").split("\t", 2) for line in source if line.strip()]
    if any(len(row) != 3 for row in text_rows):
        raise ValueError(f"{language}/{original_set}: malformed template row")

    missing_keys = set(map(tuple, labels[KEYS].to_numpy())) - {tuple(row[:2]) for row in text_rows}
    if missing_keys:
        boundary = re.compile("|".join(
            re.escape(f"{article_id}\t{paragraph_number}\t")
            for article_id, paragraph_number in sorted(missing_keys)))
        recovered_rows = []
        for article_id, paragraph_number, text in text_rows:
            matches = list(boundary.finditer(text))
            previous_end = 0
            current_key = (article_id, paragraph_number)
            for match in matches:
                recovered_rows.append([*current_key, text[previous_end:match.start()]])
                current_key = tuple(match.group().rstrip("\t").split("\t"))
                previous_end = match.end()
            recovered_rows.append([*current_key, text[previous_end:]])
        text_rows = recovered_rows

    texts = pd.DataFrame(text_rows, columns=[*KEYS, "text"])
    joined = labels.merge(texts, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"{language}/{original_set}: labels and paragraphs do not match")

    label_sets = joined["labels"].map(lambda value: set(filter(None, value.split(","))))
    unknown = set().union(*label_sets) - set(TECHNIQUES)
    if unknown:
        raise ValueError(f"{language}/{original_set}: unknown labels {sorted(unknown)}")
    for technique in TECHNIQUES:
        joined[technique] = label_sets.map(lambda values, t=technique: int(t in values))
    joined["paragraph_number"] = joined["paragraph_number"].astype(int)
    joined["original_set"] = original_set
    return joined[["article_id", "paragraph_number", "original_set", "text", *TECHNIQUES]]


def main() -> None:
    for language in ["en", "pl"]:
        dataset = pd.concat(
            [load_semeval_split(language, original_set) for original_set in ["train", "dev"]],
            ignore_index=True,
        )
        dataset.to_csv(SEM_EVAL / f"{language}.csv", index=False)
        print(language, dataset.shape, dataset["original_set"].value_counts().to_dict())


if __name__ == "__main__":
    main()
