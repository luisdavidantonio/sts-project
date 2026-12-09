# STS project: review of `sts.ipynb` and course-coverage checklist

Notebook reviewed: the single-notebook version `sts.ipynb` (ALL 0.8413, S3+S4 ensemble with LSA).
Reworked notebook: [`notebooks/sts-Chakraborty-Antonio.ipynb`](../notebooks/sts-Chakraborty-Antonio.ipynb). It is self-contained (no `src/` imports) and reads the data from `data/resources/` (or `STS_DATA_DIR`).

Sources checked:
- The assignment PDF. It matches the lab site's project page word for word: https://smedina-upc.github.io/ihlt/sts/index.html, source `sts/sts.md` in the `smedina-upc/ihlt` repository.
- The 9 lab-session slide decks on the same site.
- The theory lectures linked from https://www.cs.upc.edu/~turmo/ihlt/plan32j/IHLT.html (02 document structure, 03 morphology, 05 lexical semantics, 06 WSD, 07 word sequences, 09 parsers).
- Our own lab notebooks (Labs 2, 3, 6 and 7 are STS exercises on SMTeuroparl).

---

## 1. Does the original notebook meet the assignment?

| Requirement (statement / grading) | Original notebook | Verdict |
|---|---|---|
| Use the SemEval-2012 Task 6 data and Pearson | Yes. Also ALLnorm and Mean, and re-scores all 89 official runs | OK |
| "Explore some lexical dimensions" | 37 lexical measures | OK |
| "Explore the syntactic dimension alone" | Delexicalised POS and dependency measures (24) | OK |
| "Explore the combination of both" | Lemma+POS, lexicalised dependency triples, subject/object/negation (16), plus models on L+S | OK |
| "Add new components (optional)" | WordNet, NE, LSA | OK, but see LSA below |
| "Already generated word or sentence embeddings are not allowed" | Nothing pre-trained. **But** LSA is a sentence embedding we train ourselves, and Lab 1 words the rule as "Not word neither sentence embeddings should be allowed" | **Risky**: moved to the optional appendix |
| "No other source data is allowed" | Only the task data, WordNet and the spaCy model (both course tools). No `wordnet_ic` | OK |
| "Compare and comment the results among them and among the official results" | Tables only, **not a single sentence of commentary** | **Missing** |
| Analysis and Representation of Results (40% of the grade) | No plots, no discussion, NNLS/ridge weights computed but never shown, no per-domain discussion, no error analysis | **Main gap** |
| Results (20%) | ALL 0.8413, rank 1/90 (the scale saturates at 0.7562) | OK |
| Code readability and efficiency (5%) | 11 assertion "self-check" cells, a timer in every cell, pip/tar/upload plumbing, joblib + threadpoolctl harness, duplicated helpers | Needs cleaning |
| Use of NLP libraries and resources (5%) | Good spaCy use. Course tools missing: no Lesk WSD (Lab 6), no words+NE view (Lab 7), rapidfuzz instead of the edit distance from the course | Improve |
| Writing | Terse, specification-like ("Self-check", "cv_ALL", "S3+S4") | Rewrite as a report |

## 2. What stays in the main notebook and what becomes optional

**Main notebook** (everything the statement asks for, built with course techniques):
- Data loading and the official metrics. The 89 official runs are re-scored, and one printed line confirms that the baseline (0.3110) and the winner (0.8239) are reproduced.
- One spaCy pass (tokens, lemmas, UPOS, dependencies, NEs, noun chunks), Lesk senses (NLTK) and WordNet.
- The Lab 2 / 3 / 6 / 7 exercises extended to all five test sets, as the starting point.
- The lexical, syntactic-alone, lexical+syntactic and semantic measure groups.
- Strategies from the project's "Strategies" slide: S1 (one measure), S2 (plain average and learned non-negative weights) and S3 (Ridge/SVR on the vector of measures, unified vs per-domain, chosen by 10-fold CV on train).
- Results, the comparison with the official runs, weights, ablation, error analysis and conclusions.

**Optional experiments (appendix, not in the final system):**
- LSA cosine (embedding-rule risk; it also generalises badly: train 0.70 vs test 0.47 in the original run).
- S4: ridge directly on sparse `[|v1-v2|, v1*v2]` TF-IDF pair representations.
- The S3+S4 average.

**Removed:**
- The 11 self-check cells and the per-cell timers.
- The `ensure_packages` pip installer and the rapidfuzz dependency.
- The tempfile tar tests and the Colab upload widget (simple instructions replace them).
- The CSV / `final_run` exports.
- The joblib/threadpoolctl harness and the `Candidate` class.
- Gradient boosting (it was never selected) and Jaro–Winkler and token-set ratio (not course material, and redundant with the char n-gram and edit measures).
- Duplicated helpers: `_content` vs `content_lemmas`, `_root` vs `_root_pos`, two copies of the dependency-triple code, two TF-IDF/LSA code paths.

## 3. Course-coverage checklist

Legend: ✅ taught in IHLT and used · ➕ extension, justified in the notebook · ⬜ taught but not used (reason given)

### Lab sessions

| Lab | What the lab covers | Used in the project? |
|---|---|---|
| 1 Framework | NLTK, spaCy, FreeLing; corpus readers; stopwords | ✅ spaCy as the main pipeline, NLTK for WordNet/Lesk/edit distance; stopwords to select content words |
| 2 Document structure | Tokenizers (NLTK, spaCy, TextServer); **Jaccard, Dice, overlap, cosine**; exercise: word Jaccard on STS | ✅ the four set measures on every view; the exercise is the first row of the starting-point table |
| 3 Morphology | POS tags, WordNet lemmatizer, spaCy lemmas/POS/stopwords; exercise: lemma Jaccard on STS | ✅ lemmas, UPOS, content-word filter; the exercise is the second row of the starting-point table |
| 4 Part of speech | HMM, TnT, perceptron, CRF taggers on Treebank | ✅ indirectly (spaCy's tagger). We do not train our own tagger, because spaCy's is more accurate and the lab compared taggers, not STS |
| 5 Lexical semantics | WordNet synsets, hypernyms; **path, LCH, Wu–Palmer, Lin** similarities; SentiWordNet | ✅ path and Wu–Palmer inside the word alignment. ⬜ LCH: a monotone function of the same path length, so it picks the same synset pair as path. ⬜ Lin: needs Brown information-content counts, i.e. external corpus data. ⬜ SentiWordNet: polarity is not similarity |
| 6 WSD | **Lesk (NLTK)**, UKB (TextServer); exercise: sense Jaccard on STS | ✅ Lesk senses (Jaccard measure + starting-point row). ⬜ UKB: needs TextServer credentials, so the notebook would not be reproducible |
| 7 Word sequences | NERC (NLTK, spaCy), multiword merging, NP chunking / IOB; exercise: words + NEs on STS | ✅ words+NE Jaccard, NE and NE-label overlap, noun-chunk heads and counts |
| 8 Parsing | CFG chart parsers, PCFG/Viterbi, **spaCy dependencies** | ✅ dependency labels, delexicalised and lexicalised dependency triples, root, subject/object, negation, tree depth. ⬜ Constituency/PCFG: the Treebank PCFG does not cover the vocabulary of our sentences, and dependencies already give the relations we need |
| 9 Coreference | spaCy-experimental, coreferee, TextServer | ⬜ Not applicable: each STS item is one or two short sentences without cross-sentence references |

### Theory lectures

| Lecture | Relevant content | Used? |
|---|---|---|
| 02 Document structure | Tokenization, sentence splitting, character n-grams (language identification) | ✅ char 3/4-grams and char TF-IDF |
| 03 Morphology | Morphological analysis, **edit distance** (spell correction) | ✅ `nltk.edit_distance` on lemma sequences |
| 04 POS tagging | HMMs | ✅ via spaCy |
| 05 Lexical semantics | WordNet and its similarities; LSA / embeddings named as corpus resources "studied in AHLT" | ✅ WordNet. LSA appears only in the optional appendix |
| 06 WSD | Lesk and variants, UKB/PageRank, supervised WSD (NB, kNN, SVM) | ✅ Lesk |
| 07 Word sequences | NERC (rules, CRF, SVM), NP chunking | ✅ spaCy NER and noun chunks |
| 08–09 Parsing | CFGs, CKY, PCFGs, Earley | ✅ dependencies (spaCy). Constituency is not used (see Lab 8) |
| 10 Coreference | Mention-pair and entity models | ⬜ Not applicable |

### Techniques that go beyond the course (➕) and how each is justified

| Extension | Why we use it |
|---|---|
| IDF weighting, TF-IDF cosines (word 1–2-grams, char 2–5-grams) | Standard IR weighting, so that rare content words count more than frequent ones. Used by the top systems (TakeLab, UKP) whose papers are linked from the project page. Fitted on train only |
| Length ratio, number agreement | TakeLab's number features. MSRpar contains many numbers, and a changed number changes the meaning |
| Learned weights (NNLS) and regression on the vector of measures (Ridge, SVR) | Asked for explicitly by the project's "Strategies" slide ("Use ML to learn weights for weighted average", "predict a score from a vector of distances"). SVMs are mentioned in Lectures 6 and 7 |
| Per-domain ("specialised") models | The dataset name of each test file was part of the official release; UKP and TakeLab trained one model per dataset. We compare unified vs specialised and choose between them on train CV only |
| WordNet word alignment (Mihalcea et al., 2006) | It combines the Lab 5 similarities into a sentence score. Used by UNT, UKP and others in the task |
| LSA, S4, S3+S4 (appendix only) | Shown as optional experiments and not used in the final system |

## 4. Results of the reworked notebook

Run from scratch (archives extracted, sentences parsed) in about 2.5 minutes on a laptop CPU. A second run gave identical outputs.

| System | Test ALL | Official rank (of 90) | Notes |
|---|---|---|---|
| Original final system (S3+S4 ensemble incl. LSA) | 0.8413 | 1 | Uses LSA and S4 |
| **New final system** (S3: Ridge α=10, per-dataset, L+S+Sem) | **0.8195** | **2** | Course techniques plus justified extensions. ALLnorm 0.8589 (2nd), **Mean 0.6852 (1st of all runs)** |
| Optional: S3+S4 average (appendix) | 0.8546 | 1 | Train CV 0.888; reported, not used as final |
| Best lab exercise (lemma Jaccard) | 0.5106 | — | Starting point |

The Results part of the grade saturates at 0.7562, so it is 10/10 for both the old and the new final system.

Findings worth presenting (all discussed in the notebook):
- Syntax alone is useless as a single measure (≤ 0.10 ALL). With per-dataset models it reaches 0.55 ALL, but only 0.31 Mean. ALL partly rewards placing each dataset on the right part of the scale.
- NNLS keeps 8 of 81 measures. The negation-mismatch weight comes out *positive* because of a Simpson's-paradox effect: within each dataset a mismatch lowers the gold score, but most mismatches are in high-scoring SMTeuroparl.
- 9 of the 10 largest errors are OnWN gloss pairs with no shared words. The other one is a misspelling (*kangroo*).
- The system is strong on the surprise datasets (2nd on SMTnews, 7th on OnWN) and weakest on SMTeuroparl (22nd).

## 5. Things to double-check before submitting

- Run the notebook once on Colab (Runtime → Run all) with the four `.tgz` files from the project page uploaded to `/content`. I tested it locally with the `.tar` versions; the code accepts both.
- The slides (`sts-Chakraborty-Antonio.pdf`) still need to be made. The five figures and the tables in Sections 9–11 are meant to be reused there.
- The final system is 2nd, not 1st as in the old notebook. That was our deliberate choice: course-aligned techniques over the best score. The ensemble that would be 1st is in the appendix, and it is worth mentioning in the presentation.
