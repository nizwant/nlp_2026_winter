"""The consistency scores, the AUROC and the task metrics of the report, on hand-computed examples."""

import math

import numpy as np
import pytest
from consistency_signals import auc, sampled_table

from routing.semeval import apply_thresholds, evaluate, tune_thresholds

LABELS = ["A", "B", "C"]


def row(gold, *samples, valid=True):
    return {"id": "x", "gold": gold, "samples": [{"pred": s, "valid": valid} for s in samples]}


def test_consistency_scores_of_five_samples():
    rows = [
        row(["A"], ["A"], ["A"], ["A", "B"], [], ["A"]),
        row([], [], [], [], [], []),
        row(["A"], ["A"], ["A"], ["A"], ["A"], ["A"], valid=False),  # unparseable: dropped
    ]
    t = sampled_table(rows, LABELS)
    assert t["n_dropped"] == 1
    # A is named 4 times, B once: H = 4*1 + 1*4 = 8; the vote keeps A only (more than half)
    assert t["h"].tolist() == [8, 0]
    assert t["vote"].tolist() == [[True, False, False], [False, False, False]]
    # pairwise Jaccard over the 10 pairs sums to 4.5; two empty sets count as identical
    assert t["jaccard"] == pytest.approx([0.45, 1.0])
    # the modal set {A} is 3 of 5 answers
    assert t["modal"] == pytest.approx([0.6, 1.0])


def test_auroc_ties_count_half_and_one_class_is_undefined():
    y = np.array([1, 1, 0, 0])
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert math.isnan(auc(np.array([1, 1]), np.array([0.1, 0.2])))


def test_micro_f1_exact_set_and_macro_over_present_labels():
    gold = [("A",), (), ("A", "B"), ("B",)]
    pred = [("A",), (), ("A",), ("C",)]
    m = evaluate(gold, pred, LABELS)
    # tp 2, fp 1, fn 2
    assert m["micro_f1"] == pytest.approx(4 / 7, abs=1e-4)
    assert m["exact_match"] == 0.5
    # A: F1 1, B: F1 0; C has no gold positive and is left out
    assert m["macro_f1"] == 0.5


def test_thresholds_tuned_on_separable_scores_recover_gold():
    gold = [("A",), ("A",), (), ()] * 5
    scores = np.array([[0.9, 0.1, 0.1], [0.8, 0.2, 0.1], [0.3, 0.1, 0.2], [0.2, 0.1, 0.1]] * 5)
    thresholds = tune_thresholds(scores, gold, LABELS)
    assert apply_thresholds(scores, thresholds, LABELS) == gold
