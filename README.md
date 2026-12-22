# Semantic Textual Similarity without Embeddings

**Authors**: Soham Chakraborty, Luis David Landicho Antonio

A system for SemEval-2012 Task 6: predict how close in meaning two sentences are, from 0 (different topics) to 5 (completely equivalent). It combines 81 lexical, syntactic and semantic similarity measures with one Ridge regression per dataset, and uses no pre-trained word or sentence embeddings.

- [Notebook](notebooks/sts-Chakraborty-Antonio.ipynb): method, results and analysis
- [Slides](presentation/sts-SohamChakraborty-LuisDavidLandichoAntonio.pdf)

## Results

Pearson correlation on the test set. The model was selected by cross-validation on the training set only.

| System | ALL | ALLnorm | Mean |
|---|---|---|---|
| Best official run (UKP-run2) | 0.8239 | 0.8579 | 0.6773 |
| **Ours** | **0.8195** | **0.8589** | **0.6852** |
| Official baseline (token cosine) | 0.3110 | 0.6732 | 0.4356 |

Among the 89 official runs plus ours, the system ranks 2nd on ALL and ALLnorm, and 1st on Mean.

## Run it

Requires Python 3.12.

1. Install the dependencies:

   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. Download the data into `data/resources/`:

   ```bash
   mkdir -p data/resources
   for name in trial train test-gold task6-submissions; do
     curl -fL -o "data/resources/$name.tgz" "https://smedina-upc.github.io/ihlt/sts/resources/$name.tgz"
   done
   ```

   The notebook extracts the archives. To keep the data elsewhere, set `STS_DATA_DIR` to its folder.

3. Open the notebook with `.venv` as the kernel and run all cells. It takes about one minute on a recent laptop. NLTK downloads WordNet on the first run.

The data is not included in this repository. Its use is subject to the Microsoft Research license terms listed in `train/00-readme.txt`.
