"""Offline unit tests for GQR-unseen-domain (no downloads).

Run: uv run --with pytest pytest tests
"""

import math
from pathlib import Path

import pandas as pd
import pytest

from gqr.core import unseen, unseen_domain
from gqr.core.background import OverlapIndex, fingerprint
from gqr.core.unseen import UNSEEN_ID_SETS
from gqr.core.unseen_domain import (
    CLINC_INTENTS,
    CLINC_SET,
    SOURCES,
    STACKEXCHANGE_SET,
    UNSEEN_DOMAIN_LABEL,
    screen,
    select_unseen_domain,
    unseen_domain_scores,
)


def test_sources_are_pinned_and_new_to_the_benchmark() -> None:
    assert all(len(revision) == 40 for repo, revision in SOURCES.values())
    benchmark_repos = {source[1] for source in UNSEEN_ID_SETS.values()}
    assert not benchmark_repos & {repo for repo, revision in SOURCES.values()}
    assert len(CLINC_INTENTS) == 7


def test_select_screens_dedups_and_splits() -> None:
    seen = OverlapIndex(["What is the statute of limitations for breach of contract in Texas"])
    questions = [f"how long should dough number {i} rest before baking bread" for i in range(8)]
    stackexchange = questions + [
        "what is the statute of limitations for breach of contract in texas today",  # GQR overlap
        "hi",  # too short
        questions[0].upper(),  # duplicate after normalization
        "word " * 1_500,  # too long
    ]
    clinc = [
        "what can I use instead of butter",
        "how many cups are in a litre",
        questions[3] + " in a cold kitchen",  # shares an 8-word shingle with a kept question
    ]

    rows, stats = select_unseen_domain(stackexchange, clinc, seen, test_size=2, eval_size=2)

    assert stats[STACKEXCHANGE_SET] == {
        "raw": 12, "length": 2, "duplicate": 1, "gqr_overlap": 1, "near_duplicate": 0,
        "id_topic_train_eval": 0, "used": 8,
    }  # fmt: skip
    assert stats[CLINC_SET]["near_duplicate"] == 1
    assert rows.groupby(["dataset", "split"]).size().to_dict() == {
        (CLINC_SET, "test"): 2,
        (STACKEXCHANGE_SET, "eval"): 2,
        (STACKEXCHANGE_SET, "test"): 2,
        (STACKEXCHANGE_SET, "train"): 4,
    }
    assert set(rows["label"]) == {UNSEEN_DOMAIN_LABEL}
    # the seed, the salts and the order of the splits decide the reference build
    assert fingerprint(rows["text"]) == "a1bfcd5b944ef60e8b8d9b5de4b3f06105735a6b861b7c5fc39ae0f6da720d91"


def test_first_spelling_in_row_order_is_kept() -> None:
    lower, upper = "how to poach an egg", "How to poach an egg"
    for spellings in ([lower, upper], [upper, lower]):
        assert screen(spellings, OverlapIndex(), OverlapIndex(), "salt")[0] == spellings[:1]


def test_train_and_eval_hold_no_query_with_an_id_domain_keyword() -> None:
    cooking = [f"how do I keep pasta number {i} from sticking together" for i in range(6)]
    legal = [f"is it legal to sell jam number {i} without a licence" for i in range(6)]

    rows, stats = select_unseen_domain(cooking + legal, [], OverlapIndex(), test_size=4, eval_size=2)

    tuned = rows[rows["split"] != "test"]["text"]
    assert not tuned.str.contains("legal").any()
    in_test = rows[rows["split"] == "test"]["text"].str.contains("legal").sum()
    assert stats[STACKEXCHANGE_SET]["id_topic_train_eval"] == len(legal) - in_test


def test_scores_macro_average_rejection_and_routing_over_sets() -> None:
    frame = pd.DataFrame({"dataset": ["a", "a", "b", "b"], "predictions": [3, 4, 4, 0]})
    scores = unseen_domain_scores(frame)
    assert math.isclose(scores["unseen_domain_rejection"], 0.25)  # (0.5 + 0.0) / 2
    assert math.isclose(scores["unseen_domain_accuracy"], 0.5)  # (0.5 + 0.5) / 2
    assert scores["rejection_per_dataset"] == {"a": 0.5, "b": 0.0}
    assert scores["accuracy_per_dataset"] == {"a": 0.5, "b": 0.5}


def test_score_batches_the_test_split(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = pd.DataFrame(
        {
            "text": ["how do I poach an egg", "what is a roux", "how to proof yeast"],
            "label": UNSEEN_DOMAIN_LABEL,
            "domain": "cooking",
            "dataset": [STACKEXCHANGE_SET, CLINC_SET, STACKEXCHANGE_SET],
            "split": ["test", "test", "train"],
        }
    )
    monkeypatch.setattr(unseen_domain, "load_or_build", lambda *args: rows)
    batches: list[list[str]] = []

    def reject_all(batch: list[str]) -> list[int]:
        batches.append(batch)
        return [3] * len(batch)

    scores = unseen_domain.score_unseen_domain_batch(reject_all, batch_size=1)

    assert batches == [["how do I poach an egg"], ["what is a roux"]]
    assert scores["unseen_domain_rejection"] == 1.0
    assert unseen_domain.score_unseen_domain(lambda text: 4)["unseen_domain_accuracy"] == 1.0
    assert unseen_domain.load_unseen_domain_dataset("train")["text"].tolist() == ["how to proof yeast"]
    with pytest.raises(ValueError, match="split must be one of"):
        unseen_domain.load_unseen_domain_dataset("dev")


def test_incomplete_screen_is_not_cached_and_a_cached_build_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    questions = [f"why does my sourdough starter number {i} smell like acetone" for i in range(4)]
    missing = {"sets": ["dkhate"]}
    monkeypatch.setenv("GQR_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(unseen, "_seen_index", lambda: (OverlapIndex(), missing["sets"]))
    monkeypatch.setattr(unseen_domain, "source_texts", lambda: (questions, ["how long do eggs last"]))
    monkeypatch.setattr(unseen_domain, "EXPECTED_SHA256", None)

    with pytest.warns(UserWarning, match="dkhate"):
        first = unseen_domain.load_unseen_domain_dataset("test")
    assert len(first) == 5
    assert not list(tmp_path.glob("*.parquet"))

    missing["sets"] = []
    unseen_domain.load_unseen_domain_dataset("test")
    assert [path.name for path in tmp_path.glob("*.parquet")] == ["unseen-domain-cooking_seed22.parquet"]

    monkeypatch.setattr(unseen_domain, "source_texts", lambda: pytest.fail("the cache was not used"))
    monkeypatch.setattr(unseen_domain, "EXPECTED_SHA256", "0" * 64)
    with pytest.warns(UserWarning, match="differs from the reference"):
        unseen_domain.load_unseen_domain_dataset("test")

