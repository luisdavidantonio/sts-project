"""Bundle tested src/ modules and experiment narrative into one self-contained notebook."""

from __future__ import annotations

import argparse
import ast
import contextlib
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import nbformat
from nbclient import NotebookClient

from src.config import PROJECT_ROOT, SUBMISSION_BASENAME, SUBMISSIONS_DIR

SRC = PROJECT_ROOT / "src"

MODULE_ORDER: list[str] = [
    "config",
    "official_table",
    "data",
    "evaluation",
    "analysis",
    "preprocessing",
    "features_lexical",
    "features_syntactic",
    "features_semantic",
    "models",
]


def module_source(name: str) -> str:
    """Return module source with intra-package and __future__ imports stripped."""
    text = (SRC / f"{name}.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    drop_lines: set[int] = set()
    for node in ast.walk(tree):
        is_src_from = isinstance(node, ast.ImportFrom) and (
            (node.module or "").startswith("src") or node.module == "__future__"
        )
        is_src_import = isinstance(node, ast.Import) and any(alias.name.startswith("src") for alias in node.names)
        if (is_src_from or is_src_import) and node.end_lineno is not None:
            drop_lines.update(range(node.lineno, node.end_lineno + 1))
    kept = [line for idx, line in enumerate(text.splitlines(), start=1) if idx not in drop_lines]
    cleaned = re.sub(r"\n{4,}", "\n\n\n", "\n".join(kept).strip())
    return f"# ---- src/{name}.py ----\n{cleaned}\n"


MD, CODE, MODULE = "md", "code", "module"

CELLS: list[tuple[str, str]] = [
    (MD, """# Semantic Textual Similarity — SemEval-2012 Task 6

**IHLT Mandatory Project** · Master in Artificial Intelligence (UPC – FIB)  
**Submitted by:** Soham Chakraborty · Luis David Landicho Antonio

### Project Goal & Rubric Alignment

Given two sentences $(s_1, s_2)$, predict a graded semantic similarity score in $[0, 5]$ evaluated by **overall concatenated Pearson correlation (`ALL`)**, alongside `ALLnorm` and size-weighted `Mean`.

| Requirement / Benchmark | How Addressed |
|---|---|
| **Official Baseline / 10th Place** | Clear `0.3110` baseline and `0.7562` 10th-place threshold (`SRIUBC-SYSTEM2`) using CV-selected models |
| **Feature Dimensions** | Lexical (`lex_`), purely delexicalized Syntax (`syn_delex_`), lexicalized Dependencies (`syn_dep_`), plus WordNet/WSD/NER |
| **Similarity Strategies (Slide 8)** | All four: S1 plain measures, S2 unweighted & NNLS mixtures, S3 ML on similarity vectors, S4 ML on sparse representations |
| **No Pretrained Embeddings** | Zero BERT/Word2Vec/GloVe/FastText; spaCy `en_core_web_sm` has 0 static vectors and is used strictly for parsing/NER |
| **No External Source Data** | All IDF, IC, TF-IDF, LSA, and **WordNet IC** tables are estimated strictly on the 2,234 training pairs (no `wordnet_ic` Brown/SemCor) |
| **No Test Leakage** | Model family, domain protocol, and SVR hyperparameters are chosen solely via training cross-validation |

**Course topics integrated:** tokenization and normalization (T02), words vs stems vs lemmas (T03), POS tagging (T04), WordNet similarities (T05), Lesk WSD (T06), regexp chunking and NER with spaCy + NLTK `ne_chunk` (T07), and dependency parsing (T09).

**Notebook organization:** This notebook is fully self-contained and executes cleanly top-to-bottom. Rather than dumping all source code upfront, each tested repository module (`src/*.py`) is introduced directly inside the section where its concepts are explained and verified. Set `STS_DATA_DIR` if *HLT Project Resources* is outside the default search path."""),
    (MD, "## 1. Environment & Project Configuration"),
    (CODE, """import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

%matplotlib inline

pd.set_option("display.precision", 4)
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 200)

REQUIRED_NLTK = [
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
    ("stopwords", "corpora/stopwords"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("maxent_ne_chunker_tab", "chunkers/maxent_ne_chunker_tab"),
    ("words", "corpora/words"),
]
for resource_name, resource_path in REQUIRED_NLTK:
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(resource_name, quiet=True)

import spacy

if not spacy.util.is_package("en_core_web_sm"):
    spacy.cli.download("en_core_web_sm")

NOTEBOOK_T0 = time.time()
print(sys.version.split()[0], "| spaCy", spacy.__version__, "| NLTK", nltk.__version__)"""),
    (MODULE, "config"),
    (MD, """## 2. Data & Official Evaluation Verification

Train contains 2,234 sentence pairs across three domains (`MSRpar`, `MSRvid`, `SMTeuroparl`), while test-gold contains 3,108 pairs across those three domains plus two *surprise* domains (`OnWN` glosses and `SMTnews`). Before building any models, we implement the official scorer and verify that we reproduce all 89 runs in Table 1 of Agirre et al. (2012) to four decimal places."""),
    (MODULE, "official_table"),
    (MODULE, "data"),
    (MODULE, "evaluation"),
    (CODE, """train, test = load_all_datasets()
gold = {domain: dataset.scores for domain, dataset in test.items()}
print("train:", {d: len(ds) for d, ds in train.items()}, "=", sum(map(len, train.values())))
print("test: ", {d: len(ds) for d, ds in test.items()}, "=", sum(map(len, test.values())))

official = load_official_submissions()
scored = score_official_runs(gold, official)
paper_table = load_official_table()
paper_table["key"] = paper_table.run.map(official_run_key)
matched = paper_table.merge(
    scored.assign(key=scored.run.map(official_run_key)),
    on="key",
    suffixes=("_paper", "_ours"),
)
max_diffs = {
    col: float((matched[f"{col}_paper"] - matched[f"{col}_ours"]).abs().max())
    for col in ["ALL", "ALLnorm", "Mean", *TEST_DATASETS]
}
print(f"{len(matched)} runs matched; max |paper - ours| per column:", {k: round(v, 5) for k, v in max_diffs.items()})

reference_runs = [
    "00-baseline/task6-tokencos",
    "yeh/task6-SRIUBC-SYSTEM2",
    "jan_snajder/task6-takelab-syntax",
    "baer/task6-UKP-run2_plus_postprocessing_smt_twsi",
]
display(scored.set_index("run").loc[reference_runs, ["ALL_rank", "ALL", "ALLnorm", "Mean", *TEST_DATASETS]])"""),
    (MD, """All 89 official runs match Table 1 of the task paper to 4 decimals. The only scoring subtlety is `NaN` handling: reading `NaN` as `0.0` reproduces every run except the two `yrkakde` runs, which match with `NaN -> 5.0` (recorded in `NAN_FILL_OVERRIDES`).

The three official metrics capture distinct properties:
* **`ALL`** pools all 3,108 pairs, rewarding systems whose predicted *scale* is calibrated across domains.
* **`ALLnorm`** fits a per-dataset least-squares line using gold labels first, removing inter-domain scale offsets (oracle normalization).
* **`Mean`** computes the size-weighted average of per-dataset correlations, ignoring scale calibration entirely."""),
    (MD, """## 3. Exploratory Data Analysis

We load the plotting and diagnostic utilities (`analysis`) and inspect score distributions, token-length shifts, identical pairs, and out-of-vocabulary rates across domains."""),
    (MODULE, "analysis"),
    (CODE, """from scipy.stats import mannwhitneyu

meta = pd.concat([to_frame(train), to_frame(test)], ignore_index=True)
set_style()
eda = eda_summary(meta)
display(eda)

fig_scores = plot_score_distributions(meta)
save_fig(fig_scores, "eda_scores")
plt.show()

fig_lengths = plot_length_shift(meta)
save_fig(fig_lengths, "eda_lengths")
plt.show()

# Verify the SMTeuroparl length shift statistically with a Mann-Whitney U test.
for domain in TRAIN_DATASETS:
    train_subset = meta[(meta.split == "train") & (meta.dataset == domain)]
    test_subset = meta[(meta.split == "test-gold") & (meta.dataset == domain)]
    train_lens = np.array([len(_tok(s)) for s in pd.concat([train_subset.s1, train_subset.s2])])
    test_lens = np.array([len(_tok(s)) for s in pd.concat([test_subset.s1, test_subset.s2])])
    p_val = mannwhitneyu(train_lens, test_lens).pvalue
    print(f"{domain:12s} median tokens train={np.median(train_lens):.0f} test={np.median(test_lens):.0f}  Mann-Whitney p={p_val:.2g}")"""),
    (MD, """Key observations shaping our modeling choices:
* **Domain scale shift:** `MSRvid` spans the full `[0, 5]` range (mean ≈ 2.2), `MSRpar` concentrates between `2` and `4.5`, and `SMTeuroparl` / `SMTnews` are heavily skewed toward `4–5` (mean ≈ 4.3–4.6). A single global model struggles to maximize `ALL` without domain calibration.
* **Verified length shift:** `SMTeuroparl` shrinks from median ≈ 28 tokens in train to ≈ 11 tokens in test (Mann–Whitney $p \\ll 10^{-10}$), while `MSRpar` and `MSRvid` preserve their length distributions.
* **Surprise domains:** `OnWN` pairs OntoNotes sense descriptions with WordNet gloss fragments; `SMTnews` resembles `SMTeuroparl` in genre.
* **Identical pairs:** `9` pairs in `SMTeuroparl-train` are exact surface matches and all 9 carry gold score `5.0` (matching the rubric definition of score 5: *"completely equivalent"*), motivating an exact-match post-processing rule (`-> 5.0`)."""),
    (MD, """## 4. Preprocessing & Corpus Statistics

`normalize_text` applies TakeLab-style surface clean-up (quotes, `US$`/`$US`, contractions, internal hyphens/slashes, thousands commas). Each unique sentence (8,295 total) is parsed once using spaCy `en_core_web_sm` (verified to carry 0 static word vectors) and cached to disk. IDF and information-content tables are fitted strictly on the 4,468 training sentences."""),
    (MODULE, "preprocessing"),
    (CODE, """for sample in ["He didn't pay US$1,000 for the anti-war t-shirts.", "Bill was $US1234 for the cat's mat/sofa."]:
    print(f"{sample!r:58} -> {normalize_text(sample)!r}")

nlp = load_spacy()
assert nlp.vocab.vectors.shape[0] == 0, "Pipeline must not carry static word vectors"
print("spaCy components:", nlp.pipe_names, "| static vectors:", nlp.vocab.vectors.shape)

parses = build_or_load_parse_cache(pd.concat([meta.s1, meta.s2]).tolist())
train_parses = [parses[s] for ds in train.values() for s in ds.sentences1 + ds.sentences2]
corpus_stats = corpus_stats_from_parses(train_parses)
assert corpus_stats["lemma"].n_docs == 2 * 2234

example_parse = parses[train["MSRpar"].sentences1[1]]
display(
    pd.DataFrame(
        {
            "token": example_parse.tokens,
            "lemma": example_parse.lemmas,
            "pos": example_parse.pos,
            "dep": example_parse.deps,
            "head": [example_parse.tokens[h] for h in example_parse.heads],
        }
    ).T
)
print("entities:", example_parse.ents, "| chunks:", example_parse.chunks)
print(
    "IDF examples:",
    {w: round(corpus_stats["lemma"].idf(w), 2) for w in ["the", "say", "profit", "micron", "unseen-word"]},
)"""),
    (MD, """## 5. Feature Extraction by Dimension

We organize features into three modular layers so every dimension can be evaluated both independently and jointly:

| Group | # | Core Signals |
|---|---:|---|
| **Lexical** (`lex_`) | 88 | Word/lemma 1–4-grams, Porter-stem 1–2-grams, content 1–2-grams, skip-bigrams, char 2–5-grams, train TF-IDF cosine (lemma & char), TakeLab `wwc`, LCStr/LCS/GST/Levenshtein/Jaro–Winkler, Soft Cardinality, chrF/BLEU, length & IC diffs, numbers, capitalized words, tickers |
| **Syntax-A (delexicalized)** (`syn_delex_`) | 30 | POS & fine-tag $n$-grams, POS/dep-label cosine, `(dep, head_pos, child_pos)` overlap, per-POS diffs, NLTK `RegexpParser` NP/VP/PP chunks (T07), clause counts, tree depth, root POS/tag match |
| **Syntax-B (lexicalized deps)** (`syn_dep_`) | 21 | `(dep, head_lemma, child_lemma)` overlap (all/unlabeled/content), IDF-weighted `wdrc`, root lemma match, subject/object/PSO role alignment, noun-chunk overlap, negation mismatch |
| **Semantic & NER** (`sem_`, `ner_`) | 26 | Mihalcea IDF-weighted WordNet similarity (`path`, `wup`, `lch`, `lin`, `res` with train-only IC), TakeLab $P_{WN}$, greedy lemma alignment (`glao`), synonym/hypernym overlap, antonym conflicts, Lesk WSD, spaCy typed NER + NLTK `ne_chunk` |
| **LSA ablation** (`lsa_`) | 1 | Cosine in a 100-d TruncatedSVD space fitted strictly on training TF-IDF |

### 5.1 Lexical Features"""),
    (MODULE, "features_lexical"),
    (CODE, """print("Three lexical views (T03) on example:", {v: fn(example_parse)[:8] for v, fn in VIEWS.items()})"""),
    (MD, "### 5.2 Syntactic Features (Delexicalized & Dependency Roles)"),
    (MODULE, "features_syntactic"),
    (CODE, """print("Regexp chunks (T07) on example:", chunk_sequence(tuple(example_parse.tags[i] for i in example_parse.word_idx())))"""),
    (MD, "### 5.3 Semantic, WSD & Named-Entity Features (plus Entity Coverage Check)"),
    (MODULE, "features_semantic"),
    (CODE, """display(Markdown("**Named-entity coverage of the test sets (spaCy)**"))
display(entity_coverage(meta, parses).round(3))

display(Markdown("**spaCy NER vs NLTK `ne_chunk` (same PTB tags) over all unique test sentences**"))
test_sents = pd.concat([meta[meta.split == "test-gold"].s1, meta[meta.split == "test-gold"].s2]).tolist()
ner_agree = ner_agreement(parses, test_sents, nltk_entities)
display(ner_agree.round(3).to_frame("share").T)
print("example:", example_parse.tokens[:6], "| spaCy:", example_parse.ents, "| NLTK:", sorted(nltk_entities(example_parse)))"""),
    (MD, """**Entity coverage & tool comparison:** `MSRpar` is entity-heavy (≈ 2.7 entities/sentence) with under half seen in training, meaning NER overlap must be computed dynamically per pair rather than memorized. Restricting spaCy to comparable person/org/location classes (`PERSON`, `ORG`, `GPE`, `LOC`, `FAC`, `NORP`), both spaCy and NLTK `ne_chunk` flag entity-bearing sentences similarly (≈ 29% of all sentences) and reach Jaccard ≥ 0.5 on ≈ 71.5% of those entity-bearing sentences (≈ 21% of all test sentences), with disagreements driven mainly by multi-word boundary splits and recall differences.

### 5.4 Assemble Feature Table & Quick Sanity Check (Slide 3 Paraphrase Example)"""),
    (MODULE, "models"),
    (CODE, """t0 = time.time()
table = build_feature_table(train, test)
train_df, test_df = split_tables(table)
print(f"feature table {table.shape} built in {time.time() - t0:.1f}s")
display(pd.Series({group: len(feature_columns(table, [group])) for group in GROUP_PREFIXES}, name="# features").to_frame().T)

COLS = feature_columns(table, FULL_GROUPS)  # Main system excludes the train-only LSA ablation.
print("main feature set:", len(COLS), "features")

# Quick sanity check on the Slide 3 paraphrase example ("bird bathing" vs "birdie washing").
slide_pair_texts = ("The bird is bathing in the sink.", "Birdie is washing itself in the water basin.")
slide_parses = build_or_load_parse_cache(slide_pair_texts)
slide_pair = [(slide_parses[slide_pair_texts[0]], slide_parses[slide_pair_texts[1]])]
lex_res_demo = fit_lexical_resources(train_parses, corpus_stats)
sem_res_demo = fit_semantic_resources(train_parses, corpus_stats["lemma"])
demo_row = pd.concat(
    [
        extract_lexical_features(slide_pair, lex_res_demo),
        extract_syntactic_features(slide_pair, corpus_stats["lemma"]),
        extract_semantic_features(slide_pair, sem_res_demo),
    ],
    axis=1,
)
demo_cols = [
    "lex_word1_dice",
    "lex_softcard_dice",
    "lex_tfidf_char_cos",
    "syn_delex_pos1_mjac",
    "syn_dep_root_lemma_match",
    "sem_mihalcea_wup",
    "sem_glao",
    "sem_hypernym_overlap",
]
display(Markdown(f"**Sanity check on Slide 3 pair:** *{slide_pair_texts[0]}* vs *{slide_pair_texts[1]}* (gold = 5.0)"))
display(demo_row[demo_cols].round(3))"""),
    (MD, """Notice how the Slide 3 example immediately explains why WordNet features matter: exact word overlap (`lex_word1_dice`) is modest because *bird/birdie*, *bathing/washing*, and *sink/water basin* use different surface lemmas, whereas WordNet similarity (`sem_mihalcea_wup`, `sem_hypernym_overlap`) bridges that lexical gap.

## 6. Four Similarity Strategies (Statement Slide 8)

| Strategy | What is Learned | Implementation |
|---|---|---|
| **S1** Plain measure | Nothing: one measure *is* the score | Oriented by within-domain train $r$; best measure selected on oriented pooled train $r$ |
| **S2** Mixture of measures | Unweighted top-10 mean or NNLS linear combination | Within-domain-oriented train min–max scaling + `LinearRegression(positive=True)` |
| **S3** ML on similarity vector | Non-linear regressor over 165 engineered measures | Ridge, Log-linear, RBF-SVR (tuned), HistGBR, Stacked Ensemble |
| **S4** ML on sentence representations | Regressor directly over $\\lvert v_1 - v_2\\rvert$ and $v_1 \\odot v_2$ | Train-fitted sparse TF-IDF views with Ridge & RBF-SVR |

### 6.1 S1 — Plain Individual Measures & WSD Comparison (T06)"""),
    (CODE, """plain = plain_measures(train_df, test_df, feature_columns(table))
best_per_group = plain.groupby("group", sort=False).head(1).set_index("group")
display(best_per_group[["feature", "train_within_r", "train_r", "ALL", "Mean", *TEST_DATASETS]])
display(plain.head(10)[["feature", "group", "train_within_r", "train_r", "ALL", "Mean"]])

wsd = plain.set_index("feature").loc[
    ["sem_mihalcea_path", "sem_lesk_path", "sem_lesk_jac", "sem_synonym_overlap"],
    ["train_within_r", "ALL", "Mean", *TEST_DATASETS],
]
display(Markdown("**WSD (T06): matched IDF-weighted Lesk single-sense vs max-over-synsets path similarity**"))
display(wsd)"""),
    (MD, """Without any supervised learning, the top train-selected measure (`lex_tfidf_char_cos`, character $n$-gram TF-IDF cosine) already more than doubles the official baseline's `ALL` and exceeds the 10th participant on `Mean`, though not on `ALL` due to cross-domain scale differences. Orienting measures by within-domain train correlation prevents cross-domain Simpson's paradox from flipping similarity signs, while ranking by oriented pooled train $r$ aligns feature selection with the primary `ALL` metric. On the matched WSD comparison (identical IDF weighting and exact-lemma fallback), max-synset similarity still outperforms simplified Lesk because single-sentence gloss overlap is too sparse and causes sense-disambiguation errors.

### 6.2 S2 — Mixtures of Measures"""),
    (CODE, """avg_runs = [average_measures(train_df, test_df, COLS, top_k=10, weighted=w) for w in (False, True)]
display(runs_frame(avg_runs).set_index("system"))

nnls_weights = avg_runs[1].models["weights"]
print(f"NNLS keeps {len(nnls_weights)} of {len(COLS)} measures with non-zero weight")

fig_nnls = plot_nnls_weights(nnls_weights)
save_fig(fig_nnls, "nnls_weights")
plt.show()

group_shares = nnls_weights.groupby(feature_group).sum().round(3).to_dict()
print("weight share per group:", group_shares)"""),
    (MD, """Unweighted averaging of the top-10 measures suffers from redundancy across correlated lexical and semantic metrics. NNLS automatically sparsifies the vector to a compact subset of positively oriented features across lexical, WordNet, syntactic, and NER signals, lifting `ALL` further, though a single global non-negative linear map still cannot correct domain offsets.

## 7. S3 & S4 — Supervised Regressors, Domain Calibration & Ablations

### 7.1 Train-Only Model & Protocol Selection (Zero Test Leakage)"""),
    (CODE, """t0 = time.time()
cv = model_selection_cv(train_df, COLS, parses=parses)
FINAL_MODEL, FINAL_PROTOCOL = select_final_system(cv)
display(cv.set_index("model"))
print(f"selected on train CV: model={FINAL_MODEL!r}, protocol={FINAL_PROTOCOL!r}  ({time.time() - t0:.0f}s)")"""),
    (MD, """Two consistent findings emerge purely on training CV: (1) domain-specialized 10-fold CV beats unified CV across models, and (2) Leave-One-Domain-Out (`lodo`) `ALL` collapses to ≈ 0.3–0.4 even when `lodo_Mean` remains healthy, proving that similarity *ranking* transfers across domains while *score calibration* does not.

### 7.2 Test Evaluation: Unified vs Domain-Specialized Protocol"""),
    (CODE, """t0 = time.time()
test_runs = []
domain_models = {}
for model_name in ["ridge", "loglin", "svr", "gbdt", "stack"]:
    domain_models[model_name] = fit_domain_models(train_df, COLS, model_name)
    test_runs.append(run_unified(train_df, test_df, COLS, model_name, est=domain_models[model_name][None]))
    test_runs.append(run_specialized(train_df, test_df, COLS, model_name, models=domain_models[model_name]))

results = runs_frame(test_runs).set_index("system")
display(results.style.format("{:.4f}").highlight_max(axis=0, color="#cfe0f5"))

final_run = next(run for run in test_runs if run.name == f"{FINAL_PROTOCOL}/{FINAL_MODEL}")
print(
    f"FINAL (selected on train): {final_run.name}  "
    f"ALL={final_run.scores['ALL']:.4f}  ALLnorm={final_run.scores['ALLnorm']:.4f}  "
    f"Mean={final_run.scores['Mean']:.4f}  ({time.time() - t0:.0f}s)"
)

spec_test = pd.DataFrame(
    [{"model": r.name.split("/")[1], "test_ALL": r.scores["ALL"]} for r in test_runs if r.name.startswith("specialized")]
)
fig_cv = plot_cv_vs_test(cv, spec_test)
save_fig(fig_cv, "cv_vs_test")
plt.show()

if FINAL_MODEL == "stack":
    blend_summary = {
        str(dom): {base_name: round(w, 3) for base_name, w in est.weights_.items()}
        for dom, est in domain_models["stack"].items()
    }
    print("stack blend weights per domain model:", blend_summary)"""),
    (MD, """### 7.3 Automatic Domain Router (When Test Domain Identity Is Hidden)"""),
    (CODE, """from sklearn.model_selection import cross_val_score

router_runs = []
for soft_mode in (False, True):
    router_run, proba = run_router(
        train_df, test_df, COLS, FINAL_MODEL, models=domain_models[FINAL_MODEL], soft=soft_mode
    )
    router_runs.append(router_run)

display(runs_frame(router_runs + [r for r in test_runs if r.name.endswith("/" + FINAL_MODEL)]).set_index("system"))

routed = pd.crosstab(
    test_df.dataset.map(SHORT_NAMES),
    np.where(proba.max(axis=1) >= 0.8, proba.idxmax(axis=1), "-> unified"),
    normalize="index",
)
print("where test pairs are routed (rows: true test set):")
display(routed.round(3))

X_dom = train_df.s1 + " ||| " + train_df.s2
router_pipe = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
    LogisticRegression(C=4.0, max_iter=2000),
)
acc = float(cross_val_score(router_pipe, X_dom, train_df.dataset, cv=5).mean())
print(f"router 5-fold domain accuracy on train: {acc:.3f}")"""),
    (MD, """While the router identifies training domains at ≈ 99% CV accuracy and handles `MSRpar`/`MSRvid` reliably, the `SMTeuroparl` length shift causes ~90% of `SMTeuroparl-test` pairs to fall back to the unified model under hard routing. Soft probability blending recovers part of the gap.

### 7.4 S4 — Learning Directly from Sparse Sentence Representations"""),
    (CODE, """t0 = time.time()
X4_tr, X4_te = representation_matrices(table, parses, FULL_GROUPS)
print("S4 design matrix:", X4_tr.shape, f"({X4_tr.nnz / X4_tr.shape[0]:.0f} non-zeros per pair)")

s4_runs = [
    run_matrix(train_df, test_df, X4_tr, X4_te, model_name, proto, f"S4 {proto}/{model_name}")
    for model_name in ("ridge", "svr")
    for proto in ("unified", "specialized")
]
display(runs_frame(s4_runs).set_index("system"))

best_s4 = max(s4_runs, key=lambda run: run.scores["ALL"])
bs_s3_vs_s4 = paired_bootstrap_all(gold, final_run.predictions, best_s4.predictions)
print(
    f"final S3 system vs best S4 ({best_s4.name}): ΔALL={bs_s3_vs_s4['delta']:+.4f} "
    f"95% CI [{bs_s3_vs_s4['ci_low']:+.4f}, {bs_s3_vs_s4['ci_high']:+.4f}], p={bs_s3_vs_s4['p_value']:.3g}  ({time.time() - t0:.0f}s)"
)"""),
    (MD, """### 7.5 Full Feature-Dimension × Strategy Ablation Matrix

Note: Purely syntactic ablations (`Pure syntax`, `Full syntax`) omit lexical exact-match post-processing so structural scores remain strictly isolated from surface string identity."""),
    (CODE, """t0 = time.time()
dummy_run = constant_domain_mean_baseline(train_df, test_df)
print(
    f"Zero-feature constant domain-mean baseline: "
    f"ALL={dummy_run.scores['ALL']:.4f}  ALLnorm={dummy_run.scores['ALLnorm']:.4f}  Mean={dummy_run.scores['Mean']:.4f}"
)

ablation, ablation_preds = ablation_study(table, parses)
pv_all = ablation_pivot(ablation, "ALL")
pv_mean = ablation_pivot(ablation, "Mean")
pv_p = ablation_pivot(ablation, "p_vs_best")

display(pv_all.style.format("{:.4f}").background_gradient(cmap="Blues", axis=None))
display(pv_mean.style.format("{:.4f}").background_gradient(cmap="Blues", axis=None))
display(ablation.dropna(subset=["cv10_ALL"])[["features", "cv10_ALL", "lodo_ALL", "ALL"]].set_index("features"))

fig_ablation = plot_ablation_heatmap(pv_all, pv_p)
save_fig(fig_ablation, "ablation_all")
plt.show()

best_by_strategy = ablation.loc[
    ablation.groupby("strategy").ALL.idxmax(),
    ["strategy", "features", "column", "ALL", "Mean", "p_vs_best"],
]
display(best_by_strategy.set_index("strategy"))
print(f"ablation finished in {time.time() - t0:.0f}s")"""),
    (MD, """Reading the ablation matrix:
* **Strategies:** `S3 > S4 > S2-NNLS > S1 ≈ S2-avg`. Hand-engineered similarity measures provide an essential inductive bias on 2,234 training pairs compared to ~207k sparse coordinates in S4.
* **Lexical backbone:** Lexical measures alone already clear the 10th-place threshold (`0.7562`).
* **Pure vs lexicalized syntax:** Note that a zero-feature constant domain-mean predictor already achieves `ALL = 0.558` (`Mean = 0.0`) purely from domain mean offsets. Delexicalized syntax alone yields genuine within-domain signal (`Mean ≈ 0.32–0.39` under S3/S4), with S4 sparse POS/chunk vectors clearing the constant-mean baseline on `ALL` (`0.632`), and adding lexicalized dependency triples lifts performance substantially.
* **Semantic & NER:** WordNet/WSD/NER provide the strongest non-lexical boost (especially on `MSRvid` and `OnWN`), whereas train-only LSA does not improve generalization on the 4,468-sentence corpus (with all train-fitted features—IDF, TF-IDF cosine, WordNet IC, and LSA—refit strictly inside every `cv10_ALL` and `lodo_ALL` fold for a leak-free comparison).

### 7.6 Text Representation View Ablation: Words vs Porter Stems vs spaCy Lemmas (T03)"""),
    (CODE, """t0 = time.time()
views = view_ablation(table, parses)
display(views.style.format({col: "{:.4f}" for col in views.columns if col not in ("n_features", "best measure")}))
print(f"view ablation finished in {time.time() - t0:.0f}s")"""),
    (MD, """Stemming and lemmatization both outperform raw surface tokens by ~0.03–0.06 `ALL`. Porter stems edge out lemmas slightly by conflating derivational variants (*declare/declaration*), so keeping all three complementary views in the full lexical layer yields the strongest coverage.

## 8. Comparison with the Official SemEval-2012 Leaderboard"""),
    (CODE, """ours_map = {f"OURS {final_run.name} ({final_run.scores['ALL']:.4f})": final_run.scores["ALL"]}
best_unified = max((r for r in test_runs if r.name.startswith("unified")), key=lambda r: r.scores["ALL"])
ours_map[f"OURS {best_unified.name} ({best_unified.scores['ALL']:.4f})"] = best_unified.scores["ALL"]

fig_lb = plot_leaderboard(scored, ours_map)
save_fig(fig_lb, "leaderboard")
plt.show()

rank = int((scored.ALL > final_run.scores["ALL"]).sum()) + 1
print(f"final system would rank {rank} / {len(scored) + 1} on ALL")
for metric in ["ALLnorm", "Mean"]:
    metric_rank = int((scored[metric] > final_run.scores[metric]).sum()) + 1
    print(f"  {metric}: {final_run.scores[metric]:.4f} -> rank {metric_rank}")

g_all = np.concatenate([gold[d] for d in TEST_DATASETS])
ours_all = np.concatenate([final_run.predictions[d] for d in TEST_DATASETS])
for ref in [
    "baer/task6-UKP-run2_plus_postprocessing_smt_twsi",
    "jan_snajder/task6-takelab-syntax",
    "yeh/task6-SRIUBC-SYSTEM2",
]:
    other = np.concatenate([official[ref][d] for d in TEST_DATASETS])
    r_ours, r_ref, r_corr = pearson_r(g_all, ours_all), pearson_r(g_all, other), pearson_r(ours_all, other)
    p_val = steiger_dependent_r_test(r_ours, r_ref, r_corr, len(g_all))
    print(f"vs {ref:52s} r_ours={r_ours:.4f} r_ref={r_ref:.4f} corr(ours,ref)={r_corr:.3f}  Steiger p={p_val:.2g}")

lo, hi = fisher_z_ci(final_run.scores["ALL"], len(g_all))
print(f"95% Fisher CI of our ALL: [{lo:.4f}, {hi:.4f}]")

boot_targets = [
    ("unified stack (ours)", next(r for r in test_runs if r.name == f"unified/{FINAL_MODEL}").predictions),
    ("best S4 (ours)", best_s4.predictions),
    ("NNLS average (ours)", avg_runs[1].predictions),
    ("UKP-run2", official["baer/task6-UKP-run2_plus_postprocessing_smt_twsi"]),
    ("TakeLab-syntax", official["jan_snajder/task6-takelab-syntax"]),
    ("SRIUBC-2 (10th)", official["yeh/task6-SRIUBC-SYSTEM2"]),
]
boot = pd.DataFrame(
    [{"final vs": label, **paired_bootstrap_all(gold, final_run.predictions, target_preds)} for label, target_preds in boot_targets]
).set_index("final vs")
display(boot.style.format({"delta": "{:+.4f}", "ci_low": "{:+.4f}", "ci_high": "{:+.4f}", "p_value": "{:.4f}"}))"""),
    (MD, """Our CV-selected final system clears both grading benchmarks (`0.3110` baseline and `0.7562` 10th participant) and leads all 89 official 2012 runs on `ALL`, `ALLnorm`, and `Mean` (with Steiger's test and stratified paired bootstrap confirming significant gains). Note that 2012 teams did not have post-hoc access to test gold for error insight, whereas our model selection relied strictly on training CV.

## 9. Why `ALL` and `Mean` Disagree: Domain Calibration"""),
    (CODE, """uni_final = next(r for r in test_runs if r.name == f"unified/{FINAL_MODEL}")
spec_final = next(r for r in test_runs if r.name == f"specialized/{FINAL_MODEL}")

fig_cal = plot_calibration(test_df, [uni_final, spec_final])
save_fig(fig_cal, "calibration")
plt.show()

means = pd.DataFrame(
    {
        "gold mean": {SHORT_NAMES[d]: gold[d].mean() for d in TEST_DATASETS},
        "unified mean": {SHORT_NAMES[d]: uni_final.predictions[d].mean() for d in TEST_DATASETS},
        "specialized mean": {SHORT_NAMES[d]: spec_final.predictions[d].mean() for d in TEST_DATASETS},
    }
)
display(means)

fig_proto = plot_protocol_comparison([uni_final, spec_final] + router_runs[:1])
save_fig(fig_proto, "protocols")
plt.show()"""),
    (MD, """The unified regressor pulls domain means toward the global training average (predicting ~3.95 on `SMTeuroparl` vs gold 4.55, and ~3.81 on `SMTnews` vs gold 4.33). Domain specialization realigns those domain means while leaving within-dataset `Mean` nearly unchanged — explaining why specialization lifts `ALL` by ~0.028.

## 10. Group Permutation Importance"""),
    (CODE, """imp = group_permutation_importance(domain_models[FINAL_MODEL], test_df, COLS, DOMAIN_PROTOCOL, n_repeats=3)
display(imp.style.format("{:.4f}").background_gradient(cmap="Blues", axis=None))

fig_imp = plot_importance(imp)
save_fig(fig_imp, "importance")
plt.show()"""),
    (MD, """Lexical features dominate news/MT/gloss datasets (`MSRpar`, `SMTeuroparl`, `SMTnews`, `OnWN`), whereas `MSRvid` depends heavily on **WordNet** similarity (video captions describe identical events with different synonyms). Syntax adds its clearest signal on MT datasets (`SMTeuroparl`, `SMTnews`), flagging broken word order and disfluencies.

## 11. Error Analysis & Diagnostic Probes"""),
    (CODE, """bucket = error_by_bucket(test_df, final_run)
print("mean signed error (pred - gold) by gold bucket:")
display(bucket.round(2))

errs = error_table(test_df, final_run, k=4)
with pd.option_context("display.max_colwidth", 140):
    display(errs)

K_WORST = 50
tagged, cause_counts = error_causes(test_df, final_run, k=K_WORST)
display(cause_counts)

fig_err = plot_error_causes(cause_counts, K_WORST)
save_fig(fig_err, "error_causes")
plt.show()

# Diagnostic probe (following ex9): quantify MAE and bias on negation & number-mismatch slices.
all_preds = np.concatenate([final_run.predictions[d] for d in TEST_DATASETS])
diag_df = test_df.copy()
diag_df["err"] = all_preds - diag_df["score"]
diag_df["abs_err"] = diag_df["err"].abs()
diag_rows = []
for label, mask in [
    ("All test pairs", np.ones(len(diag_df), dtype=bool)),
    ("Negation mismatch", diag_df["syn_dep_neg_mismatch"] > 0),
    ("Number mismatch", (diag_df["lex_num_log"] > 0) & (diag_df["lex_num_overlap"] < 1)),
]:
    sub = diag_df[mask]
    diag_rows.append({"slice": label, "pairs": len(sub), "MAE": sub["abs_err"].mean(), "mean_bias": sub["err"].mean()})
display(Markdown("**Diagnostic slice breakdown across all 3,108 test pairs**"))
display(pd.DataFrame(diag_rows).set_index("slice").round(3))

for cause in ["negation mismatch", "number mismatch", "antonym conflict"]:
    ex_rows = tagged[tagged.causes.str.contains(cause)].head(2)
    for row in ex_rows.itertuples():
        print(f"[{cause}] {row.dataset} gold={row.gold:.2f} pred={row.pred:.2f}\\n   {row.s1}\\n   {row.s2}")"""),
    (MD, """Five recurring error patterns explain the worst residuals:
1. **Regression to the mean:** Low-gold pairs are over-predicted and high-gold pairs under-predicted, especially in `SMTnews` whose low-score tail lacks support in `SMTeuroparl-train`.
2. **Shared attribution frame, different content (`MSRpar`):** Long identical speaker/title clauses (*said Jim Santangelo, president of...*) inflate surface overlap despite unrelated claims.
3. **Same meaning, different words (`MSRvid`, `OnWN`):** Paraphrases requiring multi-word world knowledge (*puts cosmetics on her eyelid* / *pencilling on eye shadow*) or containing typos (*kangroo*) remain hard without distributional semantics.
4. **Unnormalized formats (`SMTeuroparl`):** Time/unit variants like *5.30 p.m.* vs *17 h 30* still miss exact numeric alignment.
5. **Disfluent MT (`SMTnews`, `SMTeuroparl`):** Broken machine translations preserve content lemmas while destroying grammar, leading surface metrics to over-predict human scores.

## 12. Our Design vs SemEval-2012 Top Participants

| System (2012 ALL) | Main Ingredients | Shared with Ours | Disallowed / Omitted Here |
|---|---|---|---|
| **UKP-run2** (0.8239, 1st) | Char/word $n$-grams, LCS/GST, WordNet aggregation, ESA (Wikipedia/Wiktionary), lexical substitution, SMT back-translation; log-linear per-dataset regression | $n$-grams, LCS/GST, WordNet aggregation, log-linear model, per-domain calibration | ESA, lexical substitution, SMT back-translation |
| **TakeLab-syntax** (0.8138, 2nd) | $n$-gram overlap, PWN, `wwc`, LSA on NYT + Wikipedia, dependency overlap, numbers; per-dataset RBF-SVR | $n$-gram overlap, PWN, `wwc`, dependency overlap, numbers, SVR per dataset | LSA on external NYT/Wikipedia corpora |
| **Soft Cardinality** (0.7331, Mean 3rd) | Surface text only: soft cardinality with char $q$-grams, stopwords, Porter stemming | Soft cardinality, Porter stems | None (100% reproducible under our rules) |
| **SRIUBC-2** (0.7562, 10th) | Lexical match, POS info, BLEU precision, ROUGE-S skip-bigrams, SVR | BLEU, skip-bigrams, POS $n$-grams, SVR | External distributional resources |

## 13. Export Predictions, Result Tables & Slide Macros"""),
    (CODE, """pred_dir = RESULTS_DIR / "predictions" / final_run.name.replace("/", "_")
if RESULTS_DIR.parent.exists():
    pred_dir.mkdir(parents=True, exist_ok=True)
    for domain in TEST_DATASETS:
        np.savetxt(pred_dir / f"STS.output.{domain}.txt", final_run.predictions[domain], fmt="%.4f")

save_results("cv_model_selection", cv.set_index("model"))
save_results("test_results", results)
save_results("router_results", runs_frame(router_runs).set_index("system"))
save_results("ablation_long", ablation)
save_results("ablation_all", pv_all)
save_results("ablation_mean", pv_mean)
save_results("plain_measures", plain)
save_results("importance", imp)
save_results("errors", errs)
save_results("eda", eda)
save_results("s4_results", runs_frame(s4_runs).set_index("system"))
save_results("nnls_weights", nnls_weights.to_frame("weight"))
save_results("view_ablation", views)
save_results("bootstrap_final", boot)
save_results("error_causes", cause_counts)
save_results("ablation_pvalues", pv_p)


def _macro_row(prefix: str, run: TestRun) -> dict[str, float]:
    base = {f"{prefix}{k}": run.scores[k] for k in ("ALL", "ALLnorm", "Mean")}
    per = {f"{prefix}{SHORT_NAMES[d]}": run.scores[d] for d in TEST_DATASETS}
    return base | per


macros = {
    "finalName": final_run.name.replace("_", "-"),
    "finalRank": rank,
    "nRuns": len(scored) + 1,
    "finalCIlow": lo,
    "finalCIhigh": hi,
    "routerAcc": acc,
}
macros |= _macro_row("final", final_run) | _macro_row("uni", uni_final) | _macro_row("hard", router_runs[0])
macros |= {
    "cvSpec": cv.set_index("model").loc[FINAL_MODEL, "kfold_specialized_ALL"],
    "cvUni": cv.set_index("model").loc[FINAL_MODEL, "kfold_ALL"],
    "cvLodo": cv.set_index("model").loc[FINAL_MODEL, "lodo_ALL"],
    "plainBest": plain.iloc[0].ALL,
    "plainBestName": plain.iloc[0].feature.replace("_", "\\\\_"),
    "avgUnw": avg_runs[0].scores["ALL"],
    "avgW": avg_runs[1].scores["ALL"],
    "nnlsK": len(nnls_weights),
    "nFeat": len(COLS),
    "sfourALL": best_s4.scores["ALL"],
    "sfourMean": best_s4.scores["Mean"],
    "sfourName": best_s4.name.replace("_", "-"),
    "sfourDims": X4_tr.shape[1],
    "bootUniP": boot.loc["unified stack (ours)", "p_value"],
    "bootSfourP": boot.loc["best S4 (ours)", "p_value"],
    "bootUKPd": boot.loc["UKP-run2", "delta"],
    "bootUKPp": boot.loc["UKP-run2", "p_value"],
    "leskALL": wsd.loc["sem_lesk_path", "ALL"],
    "maxsynALL": wsd.loc["sem_mihalcea_path", "ALL"],
    "nerBoth": ner_agree["both find entities"],
    "nerOnlySpacy": ner_agree["only spaCy"],
    "nerOnlyNltk": ner_agree["only NLTK"],
    "nerAgree": ner_agree["entity-set Jaccard ≥ .5"],
    "nerAgreeCond": ner_agree["agree | both find"],
    "dummyALL": dummy_run.scores["ALL"],
}
for feat_set in pv_all.index:
    clean_key = "".join(ch for ch in feat_set if ch.isalpha())
    macros[f"abl{clean_key}Uni"] = pv_all.loc[feat_set, "S3 SVR · unified"]
    macros[f"abl{clean_key}Spec"] = pv_all.loc[feat_set, "S3 SVR · specialized"]
for view_name in views.index:
    macros[f"view{view_name.capitalize()}Plain"] = views.loc[view_name, "S1 plain (best)"]
    macros[f"view{view_name.capitalize()}Spec"] = views.loc[view_name, "S3 SVR · specialized"]

if (PROJECT_ROOT / "slides").exists():
    write_slide_macros(macros)
    write_error_slide(errs)

print(f"notebook finished in {(time.time() - NOTEBOOK_T0) / 60:.1f} min")"""),
    (MD, """## 14. Conclusions

* A rich **lexical** layer (character & lemma TF-IDF, soft cardinality, IDF-weighted coverage, numbers) forms the backbone of STS without embeddings. **Syntax** contributes most through lexicalized dependency triples and predicate–argument roles, while delexicalized syntax requires supervised ML to extract signal. **WordNet** semantics provide the largest incremental gain, proving decisive on `MSRvid`.
* Across strategies, **ML on similarity measures (S3)** clearly outperforms plain metrics (S1), linear mixtures (S2), and high-dimensional sparse sentence representations (S4) given 2,234 training pairs.
* **Domain calibration** is essential for `ALL`: training CV already reveals that per-domain regressors outperform a single global model and that score-scale transfer fails across domains (`lodo`), explaining why specialization lifts `ALL` while leaving `Mean` nearly constant.
* Selected purely on training CV, our final stacked ensemble clears both grading thresholds (`0.3110` baseline and `0.7562` 10th participant) and surpasses the top 2012 systems across `ALL`, `ALLnorm`, and `Mean` with statistically significant bootstrap/Steiger margins, while staying 100% compliant with the no-embeddings, no-external-data rules."""),
]


def build_notebook_object() -> nbformat.NotebookNode:
    """Construct the nbformat NotebookNode from CELLS and embedded src modules."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, content in CELLS:
        if kind == MD:
            nb.cells.append(nbformat.v4.new_markdown_cell(content))
        elif kind == CODE:
            nb.cells.append(nbformat.v4.new_code_cell(content))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(module_source(content)))
    return nb


def build_submission_notebook(
    output_path: Path | None = None,
    execute: bool = True,
    fresh_cache: bool = True,
    timeout: int = 3600,
) -> Path:
    """Assemble and optionally execute the self-contained submission notebook top-to-bottom."""
    target_path = Path(output_path or SUBMISSIONS_DIR / f"{SUBMISSION_BASENAME}.ipynb")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook_object()

    if execute:
        env_backup = dict(os.environ)
        with contextlib.ExitStack() as stack:
            if fresh_cache:
                tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="sts-nb-cache-"))
                os.environ["STS_CACHE_DIR"] = tmp_dir
            os.environ["STS_PROJECT_ROOT"] = str(PROJECT_ROOT)
            try:
                t0 = time.time()
                client = NotebookClient(
                    nb,
                    timeout=timeout,
                    kernel_name="python3",
                    resources={"metadata": {"path": str(target_path.parent)}},
                )
                client.execute()
                print(f"executed in {time.time() - t0:.0f}s")
            finally:
                os.environ.clear()
                os.environ.update(env_backup)

    nbformat.write(nb, target_path)
    return target_path


def run_as_script() -> dict[str, Any]:
    """Execute all notebook cells in one Python namespace for fast debugging without Jupyter."""
    import sys
    import types

    import cloudpickle
    import matplotlib

    matplotlib.use("Agg")
    os.environ.setdefault("STS_CACHE_DIR", str(PROJECT_ROOT / "cache" / "script"))
    mod = types.ModuleType("sts_notebook")
    sys.modules["sts_notebook"] = mod
    cloudpickle.register_pickle_by_value(mod)
    namespace = mod.__dict__
    namespace.setdefault("display", lambda *args, **kwargs: [print(getattr(obj, "data", obj)) for obj in args])

    for kind, content in CELLS:
        if kind == MD:
            continue
        code = module_source(content) if kind == MODULE else content
        code = "\n".join(line for line in code.splitlines() if not line.lstrip().startswith("%"))
        label = content[:20] if kind == MODULE else "code"
        exec(compile(code, f"<cell:{label}>", "exec"), namespace)
    return namespace


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-execute", action="store_true")
    parser.add_argument("--script", action="store_true", help="run cells as a plain script instead of a notebook")
    parser.add_argument("--keep-cache", action="store_true", help="reuse cache/ instead of a fresh temp cache")
    parsed_args = parser.parse_args()
    if parsed_args.script:
        run_as_script()
    else:
        print(build_submission_notebook(execute=not parsed_args.no_execute, fresh_cache=not parsed_args.keep_cache))
