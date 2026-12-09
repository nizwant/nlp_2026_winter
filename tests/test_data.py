"""SemEval preparation and the fixed split. The split tests need data/sem_eval/*.csv (README, "Data")."""

import pandas as pd
import prepare_semeval
import pytest

from routing.semeval import DATA, load

needs_csv = pytest.mark.skipif(not (DATA / "pl.csv").exists() or not (DATA / "en.csv").exists(),
                               reason="SemEval CSVs not built (scripts/prepare_semeval.py)")


def test_glued_template_rows_are_split(tmp_path, monkeypatch):
    """A template line holding two paragraphs is split at the id that only the labels file has."""
    (tmp_path / "pl").mkdir()
    base = tmp_path / "pl" / "train-labels-subtask-3"
    base.with_suffix(".txt").write_text("7\t1\tLoaded_Language\n7\t2\t\n7\t3\tRepetition,Doubt\n")
    base.with_suffix(".template").write_text("7\t1\tTitle\n7\t2\tFirst paragraph.7\t3\tSecond one.\n")
    monkeypatch.setattr(prepare_semeval, "SEM_EVAL", tmp_path)
    df = prepare_semeval.load_semeval_split("pl", "train")
    assert df["text"].tolist() == ["Title", "First paragraph.", "Second one."]
    assert df["paragraph_number"].tolist() == [1, 2, 3]
    assert df["Loaded_Language"].tolist() == [1, 0, 0]
    assert df[["Repetition", "Doubt"]].sum().tolist() == [1, 1]


def test_labels_without_a_paragraph_are_an_error(tmp_path, monkeypatch):
    (tmp_path / "pl").mkdir()
    base = tmp_path / "pl" / "dev-labels-subtask-3"
    base.with_suffix(".txt").write_text("7\t1\t\n7\t2\t\n")
    base.with_suffix(".template").write_text("7\t1\tOnly one\n")
    monkeypatch.setattr(prepare_semeval, "SEM_EVAL", tmp_path)
    with pytest.raises(ValueError, match="do not match"):
        prepare_semeval.load_semeval_split("pl", "dev")


@needs_csv
@pytest.mark.parametrize("lang, sizes, val_articles", [
    ("pl", {"pool": 1693, "val": 617, "dev": 800}, 44),
    ("en", {"pool": 6816, "val": 2682, "dev": 3127}, 134),
])
def test_split_is_fixed_and_by_whole_articles(lang, sizes, val_articles):
    df = load(lang)
    assert df.role.value_counts().to_dict() == sizes
    assert df[df.role == "val"].article_id.nunique() == val_articles
    assert df.groupby("article_id").role.nunique().max() == 1
    pd.testing.assert_frame_equal(df, load(lang))
