"""GQR-unseen-domain: queries from a domain GQR-Bench has no class for (cooking).

GQR-Bench and GQR-unseen test the three trained domains. This suite tests a fourth one in
two ways:

* a router for law, finance and healthcare should reject cooking queries (label 3),
* a router extended with the new domain, by a fourth label in its prompt or by training
  on the train split below, should route them to it (label ``UNSEEN_DOMAIN_LABEL``).

The v2 background class holds a few dozen general cooking questions, labelled 3. None of
them overlaps with these sets.

The queries come from two sources, each pinned to a commit revision: Cooking Stack
Exchange questions (train, eval and test splits) and the seven cooking intents of
CLINC150 (test only, so an extended router is also tested on a source it never trains
on). Every text passes the GQR-unseen leakage screen (no exact or 8-word-shingle overlap
with GQR-Bench train, eval, ID test, OOD test, or the v2 background class) and is
deduplicated within and across the two sources. No train or eval text matches the law,
finance or healthcare keyword patterns, so the new class does not teach a router to send
law, finance or healthcare queries to it. The test sets keep such texts.

``EXPECTED_SHA256`` pins the build, which is cached as parquet under ``$GQR_CACHE_DIR``
(default ``~/.cache/gqr``).
"""

from collections.abc import Callable, Iterable

import pandas as pd

from .background import (
    BACKGROUND_LABEL,
    OverlapIndex,
    _cache_dir,
    id_topic_hit,
    normalize,
    rank_key,
)
from .unseen import MIN_WORDS, load_or_build, predict_batches

BUILD_ID = "unseen-domain-cooking"
UNSEEN_DOMAIN = "cooking"
UNSEEN_DOMAIN_LABEL = 4
SEED = 22  # the seed of the reference build, kept so that published results stay comparable
MAX_CHARS = 6_000
STACKEXCHANGE_SET = "stackexchange_cooking"
CLINC_SET = "clinc_cooking"
# set -> (repo, revision)
SOURCES: dict[str, tuple[str, str]] = {
    STACKEXCHANGE_SET: (
        "mlfoundations-dev/stackexchange_cooking",
        "1645bd6c153a3d356f860e7af31685eced163f49",
    ),
    CLINC_SET: ("clinc/clinc_oos", "155b9c710419136e17307b80d0a13e68cd46b4ec"),
}
CLINC_INTENTS = (
    "recipe",
    "cook_time",
    "ingredients_list",
    "ingredient_substitution",
    "measurement_conversion",
    "meal_suggestion",
    "food_last",
)
# Stack Exchange questions in rank order: test, then eval, and train takes the rest.
TEST_SIZE = 1_000
EVAL_SIZE = 2_400
CLINC_TEST = 1_000
SPLITS = ("train", "eval", "test")
COLUMNS = ["text", "label", "domain", "dataset", "split"]

# sha256 over the texts of the build (Stack Exchange test, eval, train, then CLINC test).
EXPECTED_SHA256: str | None = (
    "33de0d9e968669804f3c03df68b886214ca6c5543bf7b535b0ce6cb1cf4ad637"
)


def screen(
    texts: Iterable[str], seen: OverlapIndex, kept: OverlapIndex, salt: str
) -> tuple[list[str], dict[str, int]]:
    """Clean, screen and rank the texts of one source.

    ``kept`` holds every text that passed this screen so far, from this source and from
    earlier ones, and is extended in place. A text that overlaps one of them is dropped, so
    no near-duplicate ends up in two splits or sets.
    Of several spellings that normalize identically the first one in row order is kept, which
    is deterministic because the revisions are pinned.
    """
    counts = {"raw": 0, "length": 0, "duplicate": 0, "gqr_overlap": 0, "near_duplicate": 0}
    candidates: dict[str, str] = {}
    for text in texts:
        counts["raw"] += 1
        text = str(text or "").strip()
        norm = normalize(text)
        if len(norm.split()) < MIN_WORDS or len(text) > MAX_CHARS:
            counts["length"] += 1
        elif norm in candidates:
            counts["duplicate"] += 1
        elif seen.hit(text):
            counts["gqr_overlap"] += 1
        else:
            candidates[norm] = text
    ranked = []
    for norm in sorted(candidates, key=lambda n: rank_key(n, SEED, salt)):
        text = candidates[norm]
        if kept.hit(text):
            counts["near_duplicate"] += 1
            continue
        kept.add([text])
        ranked.append(text)
    return ranked, counts


def select_unseen_domain(
    stackexchange: Iterable[str],
    clinc: Iterable[str],
    seen: OverlapIndex,
    test_size: int = TEST_SIZE,
    eval_size: int = EVAL_SIZE,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Screen both sources and split the Stack Exchange questions.

    Returns the rows (text, label, domain, dataset, split) and per-set filter statistics.
    """
    kept = OverlapIndex()
    questions, stackexchange_stats = screen(stackexchange, seen, kept, f"{UNSEEN_DOMAIN}:A")
    intents, clinc_stats = screen(clinc, seen, kept, f"{UNSEEN_DOMAIN}:B")
    rest = questions[test_size:]
    pool = [text for text in rest if not id_topic_hit(text)]
    stackexchange_stats["id_topic_train_eval"] = len(rest) - len(pool)
    parts = [
        (STACKEXCHANGE_SET, "test", questions[:test_size]),
        (STACKEXCHANGE_SET, "eval", pool[:eval_size]),
        (STACKEXCHANGE_SET, "train", pool[eval_size:]),
        (CLINC_SET, "test", intents[:CLINC_TEST]),
    ]
    rows = pd.concat(
        [
            pd.DataFrame({"text": texts, "dataset": dataset, "split": split})
            for dataset, split, texts in parts
        ],
        ignore_index=True,
    )
    rows = rows.assign(label=UNSEEN_DOMAIN_LABEL, domain=UNSEEN_DOMAIN)[COLUMNS]
    stats = {STACKEXCHANGE_SET: stackexchange_stats, CLINC_SET: clinc_stats}
    for name, counts in stats.items():
        counts["used"] = int((rows["dataset"] == name).sum())
    return rows, stats


def source_texts() -> tuple[list[str], list[str]]:
    """Raw texts of both sources at their pinned revisions."""
    from datasets import concatenate_datasets, load_dataset

    repo, revision = SOURCES[STACKEXCHANGE_SET]
    questions = load_dataset(repo, split="train", revision=revision)["instruction"]
    repo, revision = SOURCES[CLINC_SET]
    clinc = load_dataset(repo, "plus", revision=revision)
    clinc = concatenate_datasets([clinc[split] for split in ("train", "validation", "test")])
    intent_names = clinc.features["intent"].names
    cooking = [
        text
        for text, intent in zip(clinc["text"], clinc["intent"], strict=True)
        if intent_names[intent] in CLINC_INTENTS
    ]
    return list(questions), cooking


def load_unseen_domain_dataset(split: str = "test") -> pd.DataFrame:
    """One split of the unseen-domain queries, built and cached on first use.

    ``split`` is "train", "eval" or "test". Columns: text, label (``UNSEEN_DOMAIN_LABEL``),
    domain, dataset. The test split has two sets, ``stackexchange_cooking`` and
    ``clinc_cooking``. Train and eval hold Stack Exchange questions only.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    rows = load_or_build(
        "GQR-unseen-domain",
        _cache_dir() / f"{BUILD_ID}_seed{SEED}.parquet",
        COLUMNS,
        EXPECTED_SHA256,
        lambda seen: select_unseen_domain(*source_texts(), seen),
    )
    return rows[rows["split"] == split].drop(columns="split").reset_index(drop=True)


def unseen_domain_scores(unseen_domain: pd.DataFrame, pred_col: str = "predictions") -> dict:
    """Unseen-domain scores from predictions on the test split (dataset and prediction columns).

    ``unseen_domain_rejection`` is the share of queries rejected (label 3), the right answer
    of a router that does not have the domain. ``unseen_domain_accuracy`` is the share routed
    to the new domain (``UNSEEN_DOMAIN_LABEL``), the right answer of a router extended with
    it. Both are macro-averaged over the test sets, so every source weighs the same.
    """
    predictions = unseen_domain[pred_col].astype(int)
    rejected = (predictions == BACKGROUND_LABEL).groupby(unseen_domain["dataset"]).mean()
    routed = (predictions == UNSEEN_DOMAIN_LABEL).groupby(unseen_domain["dataset"]).mean()
    return {
        "unseen_domain_rejection": float(rejected.mean()),
        "unseen_domain_accuracy": float(routed.mean()),
        "rejection_per_dataset": {name: float(share) for name, share in rejected.items()},
        "accuracy_per_dataset": {name: float(share) for name, share in routed.items()},
    }


def score_unseen_domain_batch(
    model_fn: Callable[[list[str]], list[int]], batch_size: int = 32
) -> dict:
    """Unseen-domain scores of a batched model_fn (list of texts -> labels in {0, 1, 2, 3},
    or {0, 1, 2, 3, 4} for a router extended with the new domain)."""
    test = load_unseen_domain_dataset("test")
    predicted = predict_batches(test, "GQR-unseen-domain", "test", model_fn, batch_size)
    scores = unseen_domain_scores(predicted)
    summary = {k: v for k, v in scores.items() if not k.endswith("per_dataset")}
    print(f"[GQR-unseen-domain] Final scores: {summary}")
    return scores


def score_unseen_domain(model_fn: Callable[[str], int]) -> dict:
    """Unseen-domain scores of a per-text model_fn (text -> label)."""
    return score_unseen_domain_batch(
        lambda batch: [model_fn(text) for text in batch], batch_size=256
    )
