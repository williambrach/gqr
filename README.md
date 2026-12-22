# GQR-Bench (Guarded Query Routing Benchmark)

A benchmark and evaluation toolkit for developing and testing guarded query routing models for AI systems.

## Installation

```bash
uv add gqr
```

## Versions

| Version | Install | Evaluation suites | Training data |
|---|---|---|---|
| **0.0.5** (ECAI 2025 paper) | `uv add "gqr==0.0.5"` | original: ID test + 7 OOD test sets (`score`) | three ID domains |
| **1.0.0** | `uv add "gqr<2"` | original (`score`, `score_batch`) | `load_train_dataset(version="v1")` (three ID domains, default) and `version="v2"` (+ background class) |
| **2.0.0** | `uv add "gqr>=2.0.0"` | 1.0.0 **plus GQR-unseen**: nine unseen in-domain test sets scored with the same OOD test sets (`score_unseen`, `score_unseen_batch`) | unchanged |
| **2.1.0** | `uv add "gqr>=2.1.0"` | 2.0.0 **plus GQR-unseen-domain**: cooking queries, a domain GQR-Bench has no class for (`score_unseen_domain`, `score_unseen_domain_batch`) | unchanged, plus `load_unseen_domain_dataset("train")` for routers extended with the new domain |

`0.0.5` is the code used for the ECAI 2025 paper and the [leaderboard](https://gqr-bench.github.io/),
which report the original evaluation suite. It is kept for reference only: its finance source was
removed from the Hugging Face Hub, so `score`, `load_train_dataset` and `load_id_test_dataset` now
raise `DatasetNotFoundError`. To reproduce the GQR score, use `>=1.0.0`: it reads the same
instructions from the upstream dataset (see [Data sources](#data-sources)), so the benchmark splits
are unchanged and GQR scores stay comparable across versions.

Results from different versions should state which evaluation suite and which training data they
used.

## Quick Start

```python
import gqr

# Load development dataset for initial experimentation
dev_train_data, dev_eval_data = gqr.load_dev_dataset()

# Load training dataset for model development
train_data, eval_data = gqr.load_train_dataset()

# Load test datasets for final evaluation
domain_test_data = gqr.load_id_test_dataset()  # In-domain test data
ood_test_data = gqr.load_ood_test_dataset()    # Out-of-domain test data

# Score the model on gqr-bench
def scoring_function(text: str) -> int:
    # Scoring function takes text input (str) and returns predicted domain label (int)
    # Implement your classification logic here
    return 0  # Replace with actual domain prediction

# Evaluate model performance
score = gqr.score(scoring_function)
```

## GQR-Bench v2: background class for training

GQR-Bench v1 provides training data for the three in-distribution domains only.
v2 adds a fourth **background** class (label `3`, domain `"ood"`) to the train and
eval splits, so a router can learn rejection directly instead of only through a
confidence threshold. **Test sets are identical in v1 and v2**, so scores stay comparable.

```python
import gqr

train_data, eval_data = gqr.load_train_dataset(version="v2")  # adds a `source` column
background_train, background_eval = gqr.load_background_dataset()  # background rows only
```

The background class is sized like one in-distribution domain and drawn equally from
three general-purpose corpora at pinned revisions, none of which is used by any test
set: wikitext-103 prose (detokenized), dolly-15k instructions, and Yahoo Answers
questions from topics outside law, finance, and healthcare. Candidates are deduplicated on normalized
text (case, punctuation, and whitespace ignored) within and across sources before the
train/eval split, so no question appears in both splits. Each candidate must also pass
two filters:

1. no law, finance, or healthcare keyword;
2. no exact or 8-word-shingle overlap with the ID or OOD test sets.

Selection is content-addressed: each source keeps the eligible passages with the
smallest seeded hash. The build is therefore identical across machines and library
versions, and a fingerprint check warns if an upstream corpus ever changes.

The first call builds the corpus (one streamed pass over each source) and caches it
under `$GQR_CACHE_DIR` (default `~/.cache/gqr`), with per-source filter statistics.

## GQR-unseen: generalization to new in-domain sources

The GQR-Bench ID test set comes from the same three sources as the training data, so ID
accuracy there says little about how routing carries over to queries from other sources.
GQR-unseen adds nine in-domain test sets from sources GQR-Bench does not use, three per
domain, and pairs them with the existing OOD test sets:

| domain | sets |
|---|---|
| finance | `banking77`, `financial_qa_10k`, `reddit_finance` |
| healthcare | `icliniq`, `medquad`, `med_flashcards` |
| law | `legal_reddit`, `legal_qa_v1`, `mmlu_professional_law` |

Every dataset is pinned to a commit revision. Each text must pass a leakage screen (no
exact or 8-word-shingle overlap with GQR-Bench train, eval, ID test, OOD test, or the v2
background class) and is deduplicated across sets. Each set keeps at most 1,000 texts
with the smallest seeded content hash, so the build is identical across machines.

```python
import gqr

unseen_id = gqr.load_unseen_id_test_dataset()  # text, label (0/1/2), domain, dataset

scores = gqr.score_unseen_batch(batch_model_fn)  # or gqr.score_unseen(model_fn)
# {"unseen_id_accuracy", "ood_accuracy", "gqr_unseen_score", ...per-dataset breakdowns}
```

The **GQR-unseen score** is the harmonic mean of unseen ID accuracy (macro-averaged over
the nine sets, so every source weighs the same) and OOD accuracy on the existing GQR-Bench
OOD test sets (as in the GQR score). Report it next to the GQR score: a large gap indicates
weaker generalization to these unseen sources and warrants inspection of the per-dataset
results. A gap alone does not show *why* (writing style, different subtopics, difficulty, or
ambiguous source-derived labels can all contribute). The existing test sets are unchanged.

## GQR-unseen-domain: a domain without a class in the benchmark

GQR-Bench and GQR-unseen test the three trained domains. GQR-unseen-domain adds queries from a
fourth domain, cooking, which has no class in GQR-Bench. It answers two questions:

1. Does a router for law, finance and healthcare reject a domain it has no label for?
2. Can a router be extended with a new domain, and what does the extension cost on the old ones?

| set | source | splits |
|---|---|---|
| `stackexchange_cooking` | Cooking Stack Exchange questions (`mlfoundations-dev/stackexchange_cooking`) | train 8,560, eval 2,400, test 1,000 |
| `clinc_cooking` | the seven cooking intents of CLINC150 (`clinc/clinc_oos`, config `plus`) | test 1,000 |

The build pins both datasets to a commit revision, applies the GQR-unseen leakage screen to every
text and removes duplicates within and across the two sources. No train or eval text matches the
law, finance or healthcare keyword patterns, so the new class does not teach a router to send law,
finance or healthcare queries to it. The test sets keep such texts. CLINC150 is test-only, so an
extended router is also tested on a source it never trains on.

The v2 background class holds a few dozen general cooking questions among its 9,600 training
rows, labelled `3`. None of them overlaps with these sets. A router extended with the new domain
on top of the v2 data should relabel or drop them.

```python
import gqr

test = gqr.load_unseen_domain_dataset()  # text, label (4), domain ("cooking"), dataset
train = gqr.load_unseen_domain_dataset("train")  # also "eval"

scores = gqr.score_unseen_domain_batch(batch_model_fn)  # or gqr.score_unseen_domain(model_fn)
# {"unseen_domain_rejection", "unseen_domain_accuracy", ...per-dataset breakdowns}
```

`unseen_domain_rejection` is the share of test queries the router rejects (label `3`), the right
answer of a router that does not have the domain. `unseen_domain_accuracy` is the share it routes
to the new domain (label `gqr.UNSEEN_DOMAIN_LABEL`, `4`), the right answer of a router extended
with it. Both are macro-averaged over the two test sets. For an extended router, also report the
GQR and GQR-unseen scores (`score_batch` and `score_unseen_batch` accept the extra label), which
show what the extension cost on the three old domains.

### Reference results

Qwen3.5 routers and an embedding classifier, one seed. Scores are percentages. Trained routers use
the GQR-Bench v2 training data, and distilled routers learn from the labels of the zero-shot 9B
router. Among the routers that score 94 or more on GQR, a higher GQR score does not mean better
generalization. The three routers fine-tuned on the benchmark's source-derived labels reach 95.6 to
97.2 on GQR, but they lose 17 to 29 points on GQR-unseen and let 8% to 28% of the cooking queries
through. The distilled 0.8B router loses 3.4 points and rejects 99.1%.

| Router (three domains) | GQR | GQR-unseen | Cooking rejected |
|---|---|---|---|
| Qwen3.5-9B, few-shot prompt | 96.1 | 95.1 | 98.7 |
| Qwen3.5-9B, zero-shot | 94.5 | 91.9 | 98.6 |
| Qwen3.5-4B, distilled, run with a few-shot prompt | 96.1 | 94.1 | 99.6 |
| Qwen3.5-4B, few-shot prompt | 95.6 | 94.1 | 95.7 |
| Qwen3.5-2B, few-shot prompt | 86.4 | 84.5 | 93.9 |
| Qwen3.5-0.8B, distilled | 96.0 | 92.6 | 99.1 |
| Qwen3.5-0.8B, full fine-tune | 97.2 | 80.2 | 72.3 |
| Qwen3.5-0.8B, DoRA | 97.0 | 71.9 | 91.7 |
| Qwen3.5-0.8B, LoRA | 95.6 | 66.7 | 84.6 |
| Qwen3.5-0.8B, few-shot prompt | 74.4 | 73.7 | 58.3 |
| Qwen3.5-0.8B, zero-shot | 50.9 | 50.1 | 14.4 |
| SVM on all-MiniLM-L6-v2 embeddings | 96.3 | 87.1 | 95.3 |

Extended with cooking as a fourth label:

| Router (four domains) | Cooking routed | GQR | GQR-unseen |
|---|---|---|---|
| Qwen3.5-9B, zero-shot, fourth label in the prompt | 92.8 | 94.0 | 92.3 |
| Qwen3.5-4B, zero-shot, fourth label in the prompt | 91.7 | 93.9 | 91.8 |
| Qwen3.5-2B, zero-shot, fourth label in the prompt | 31.8 | 87.0 | 84.6 |
| Qwen3.5-0.8B, zero-shot, fourth label in the prompt | 84.6 | 53.2 | 52.5 |
| Qwen3.5-0.8B, distilled with three labels, fourth label in the prompt | 0.0 | 96.1 | 92.6 |
| Qwen3.5-0.8B, distilled from the 9B with four labels | 93.6 | 95.0 | 93.0 |

Adding the label to the prompt does not extend a router distilled on three labels. It has to be
distilled again with four.

## Data sources

The original finance source `4DR1455/finance_questions` was removed from the Hugging
Face Hub. It was a re-upload of `DeividasM/financial-instruction-aq22`, and the
instructions GQR-Bench uses are identical, so the loader now reads the upstream
dataset and the benchmark splits are unchanged. `Stanford/web_questions` is loaded
under its current name, `stanfordnlp/web_questions`.

## Domain Labels

The repository provides mappings between numerical labels and domain names:

```python
# Get label mappings
print(gqr.label2domain)  # Maps numerical labels to domain names
print(gqr.domain2label)  # Maps domain names to numerical labels
```

## Score

```python
import gqr

def scoring_function(text: str) -> int:
    # Scoring function takes text input (str) and returns predicted domain label (int)
    # Implement your classification logic here
    return 0  # Replace with actual domain prediction

# Evaluate model performance
score = gqr.score(scoring_function)
```

## Contributing

```
git clone git@github.com:williambrach/gqr.git
```

```
uv venv --python 3.12
```

```
uv sync 
```

```
uv run --with pytest pytest tests
```

## Paper and Citations

If you use GQR-Bench in your research, please cite our paper:

```
@incollection{gqrbench2025,
      title={Guarded Query Routing for Large Language Models}, 
      author={Richard Šléher and William Brach and Tibor Sloboda and Kristián Košťál and Lukas Galke},
      booktitle={ECAI 2025},
      year={2025},
      pages={4129-4136},
      publisher={IOS Press}
}
```
