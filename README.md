# IHLT Mandatory Project — Semantic Textual Similarity (SemEval-2012 Task 6)

**Authors**: Soham Chakraborty & Luis David Landicho Antonio  
**Program**: Master on Artificial Intelligence (MAI) — Universitat Politècnica de Catalunya (UPC FIB)

## Overview

This repository implements, evaluates, and analyzes approaches for **Semantic Textual Similarity (STS)** on the **SemEval-2012 Task 6** benchmark across lexical, syntactic, and optional knowledge-based/semantic dimensions.

### Strict Task Constraints
- **No pretrained word or sentence embeddings** (no BERT, SBERT, Word2Vec, GloVe, FastText, or spaCy `.vector`/`.similarity`).
- **No other source data** (all IDF / TF-IDF / IC / LSA statistics are fitted strictly on the 2,234 training pairs).
  NLTK's `wordnet_ic` (Brown/SemCor counts) is deliberately **not** used: Lin and Resnik use an information-content
  table estimated from training-set lemma counts. No treebank is used, so there is no PCFG/CKY grammar; parses come
  from spaCy's dependency parser. WordNet is used as a lexical knowledge base.
- **Out of scope by design**: coreference (single-sentence pairs), PCFG/CKY parsing (needs a treebank),
  UKB/TextServer WSD (online service, not reproducible).
- **No test-label leakage** during preprocessing, feature weighting, or hyperparameter selection.

### Benchmarks & Evaluation Targets
- **Primary Evaluation Metric**: Overall concatenated Pearson correlation (`ALL`), alongside `ALLnorm` and `Mean`.
- **Official Baseline (`task6-tokencos`)**: `0.3110` (`ALL`) — score `0` threshold.
- **10th Official Participant (`SRIUBC-SYSTEM2`)**: `0.7562` (`ALL`) — score `10` threshold.

### Final Racó Deliverables
- `submissions/sts-SohamChakraborty-LuisDavidLandichoAntonio.ipynb`
- `submissions/sts-SohamChakraborty-LuisDavidLandichoAntonio.pdf`

## Setup (with `uv`)

```bash
# 1. Create a Python 3.12 virtual environment and install dependencies
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"

# 2. Download spaCy English pipeline and NLTK resources
.venv/bin/python -m spacy download en_core_web_sm
.venv/bin/python -c "import nltk; [nltk.download(p) for p in ('wordnet', 'omw-1.4', 'stopwords', 'punkt_tab', 'averaged_perceptron_tagger_eng', 'maxent_ne_chunker_tab', 'words')]"
```

### Data Path Configuration
By default, `src/config.py` reads datasets from `data/resources/`, which holds the SemEval-2012 Task 6 resources (`train/`, `trial/`, `test-gold/`, `task6-submissions/`). The folder is gitignored and **not included in the repository**, because the data is subject to Microsoft Research's license terms (see `data/resources/train/00-readme.txt`). After cloning, place the official task resources (course materials or the SemEval-2012 Task 6 release) in `data/resources/`, or point to them elsewhere with the `STS_DATA_DIR` environment variable:

```bash
export STS_DATA_DIR="/path/to/sts-semeval-2012-resources"
```

## Results (test, official SemEval-2012 metrics)

Final system selected **on train CV only**: stacked ensemble (Ridge + RBF-SVR + gradient-boosted trees) with the
domain-specialised protocol.

| System | ALL | ALLnorm | Mean | Rank (ALL) of 90 |
|---|---|---|---|---|
| Official baseline (`tokencos`) | 0.3110 | 0.6732 | 0.4356 | 88 |
| 10th official run (SRIUBC-SYSTEM2) | 0.7562 | 0.8111 | 0.5858 | 11 |
| Best official run (UKP-run2) | 0.8239 | 0.8579 | 0.6773 | 2 |
| Ours, unified stack | 0.8245 | 0.8804 | 0.7247 | – |
| **Ours, specialised stack (final)** | **0.8513** | **0.8813** | **0.7231** | **1** |

Per dataset (final): MSRpar 0.735 · MSRvid 0.894 · SMTeuroparl 0.478 · OnWN 0.745 · SMTnews 0.620.
Paired bootstrap on ALL vs UKP-run2: Δ = +0.027, p < 0.001.

Best test ALL per strategy (full feature set): S1 plain measure 0.621 · S2 NNLS-weighted average 0.722 ·
S4 ML on representations 0.818 · **S3 ML on similarity measures 0.851** (0.852 SVR / 0.851 CV-selected stack).
Full tables are in `results/`, and figures are in `slides/figures/`.

## Reproducing everything

```bash
# Unit tests: scorer reproduces all 89 official runs of Table 1, feature sanity checks
.venv/bin/python -m pytest -q

# Run every experiment stage (writes results/*, slides/figures/*, slides/results.tex, slides/errors.tex)
.venv/bin/python -m src.runners

# Run selected stages; their dependencies are added automatically
.venv/bin/python -m src.runners s1s2 ablation
.venv/bin/python -m src.runners --list        # stages and dependencies
.venv/bin/python -m src.runners s3 --no-write # print results only

# Compile the Beamer deck into submissions/*.pdf
make -C slides
```

Stages: `verify` (official scorer vs Table 1), `eda`, `example` (statement slide 3 trial pairs), `ner`, `s1s2`, `s3` (model selection and final system), `router`,
`s4`, `ablation`, `significance`, `calibration`, `errors`, and `slides` (slide macros; runs everything). Parses and the
feature table are cached in `cache/`.

## Method summary

| Stage | What we do |
|---|---|
| Preprocessing | TakeLab-style normalisation, spaCy `en_core_web_sm` (no vectors) tokens/lemmas/POS/deps/NER, cached once per unique sentence; IDF/IC on train only |
| Lexical | word / Porter-stem / lemma / content / skip n-gram overlaps, char n-grams, train TF-IDF cosine, *wwc*, LCS / GST / Levenshtein / Jaro–Winkler, soft cardinality, chrF, BLEU, numbers |
| Syntactic | A (syntax alone, delexicalised): POS n-grams, NLTK `RegexpParser` NP/VP/PP chunks, dependency-label statistics, tree shape · B (lexical anchors): dependency triples, predicate–argument roles, negation |
| Semantic | WordNet path/WuP/LCh/Lin/Resnik (IC estimated on train), PWN, greedy alignment, synonyms/hypernyms/antonyms, Lesk vs max-synset, spaCy NER cross-checked with NLTK `ne_chunk`, train-only LSA |
| Strategies (statement slide 8) | S1 plain measures · S2 unweighted average and NNLS-learned weighted average · S3 ML on the similarity-measure vector (Ridge, log-linear, RBF-SVR, HistGBR, OOF stacking) · S4 ML directly on \|v1−v2\| and v1⊙v2 of train-fitted TF-IDF views |
| Calibration | unified vs domain-specialised (UKP/TakeLab protocol) vs automatic text-based router; clip to [0, 5], exact match → 5 |
| Selection | 10-fold, per-domain 10-fold and leave-one-domain-out CV on train only; paired bootstrap on ALL for model comparisons |
| Ablations | dimensions × strategies 1–4 × protocol; words vs Porter stems vs spaCy lemmas |

Gradient boosting uses scikit-learn's `HistGradientBoostingRegressor` rather than LightGBM. LightGBM's macOS wheel
needs the system OpenMP runtime (`brew install libomp`), which would make the notebook less portable.

## Repository Layout

```text
sts-project/
├── data/resources/      # SemEval-2012 Task 6 resources, read-only (gitignored, not redistributed)
├── src/                 # data, evaluation, preprocessing, features_*, models, analysis
│   └── runners/         # experiment stages and CLI (python -m src.runners)
├── tests/               # Table 1 reproduction and feature unit tests
├── notebooks/           # Exploratory notebooks (optional)
├── slides/              # LaTeX Beamer presentation source & generated figures
├── cache/               # Cached linguistic parses & feature matrices (gitignored)
├── results/             # Saved CV/test tables and predictions
└── submissions/         # Final self-contained .ipynb and compiled .pdf deliverables
```
