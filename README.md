# CSC5010 Project 1 — CBOW Word Embeddings

**Student:** Ruotong XU  
**Student ID and evaluation sampling seed:** `225040087`

## Overview

This project trains a 64-dimensional Continuous Bag of Words (CBOW) model on the full NLTK Reuters corpus and evaluates it with K-nearest neighbors, SimLex-999, and analogy questions. The submitted standard model was trained for 10 epochs on Apple MPS. A separate, seeded continuous training run studied the effect of epoch count; its predefined training-loss stopping rule ended at epoch 29. The saved checkpoints are E10, E15, E20, E25, and E29. No E30 model exists.

The saved `outputs/` files are completed experimental results. Run reproduction commands into **new** `reproductions/` directories to preserve them. Evaluation examples below always use seed `225040087`; the epoch-training initialization seed is separately `42`.

## Directory map

```text
src/                         Original CBOW sources, MPS adaptation, training and evaluation code
  cbow.py, utils.py, vocab.py  Unmodified upstream files
  cbow_mps.py                 Standard 10-epoch MPS training entry point
  train_cbow_experiment.py    Seeded epoch experiment with checkpoints and resume
  evaluate_*.py              KNN, SimLex, analogy and unified evaluation entries
  LICENSE, SOURCE_PROVENANCE.md
materials/03_evaluation_code/evaluateCD.py       Instructor's ordered KNN query list
materials/04_evaluation_data/                   SimLex-999 and analogy input files
data/nltk_data/                                 Reuters and Punkt resources
outputs/formal_training/                       Standard model, training logs and metrics
outputs/knn/, outputs/simlex/, outputs/analogy/ Original three evaluation results and figures
outputs/epoch_experiment/                       Five checkpoints, vectors and per-epoch evaluations
outputs/epoch_experiment/comparison/            Cross-epoch tables, six plots, scripts and analysis
outputs/pipeline_validation/baseline_10epoch/   Historical baseline metrics used by comparison code
requirements.txt                                Versions from the verified ai-cbow environment
```

The original model vector is `outputs/formal_training/cbow.vec` (SHA-256 `b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036`). Saved checkpoints and their vector hashes are listed in `outputs/epoch_experiment/checkpoint_manifest.json`.

## Environment and data

The verified environment used **Python 3.11.18** on macOS arm64, PyTorch **2.15.0**, NLTK **3.10.4**, NumPy **2.4.6**, SciPy **1.17.1**, Matplotlib **3.11.2**, and tqdm **4.70.1**. Full installed package versions are pinned in `requirements.txt`. Standard and extended training require an Apple MPS-capable PyTorch installation; the evaluation scripts run on CPU. PyTorch installation may need a platform-compatible build when reproducing on other hardware.

From the extracted project root:

```sh
conda create -n ai-cbow python=3.11
conda activate ai-cbow
python -m pip install -r requirements.txt
export NLTK_DATA="$(pwd)/data/nltk_data"
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/csc5010-matplotlib"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/csc5010-cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
```

The package includes `data/nltk_data/corpora/reuters.zip` and the extracted `data/nltk_data/tokenizers/punkt_tab/` resource. If those resources are unavailable in another copy, download them with:

```sh
python -m nltk.downloader -d data/nltk_data reuters punkt_tab
```

Do not alter Reuters preprocessing to compare with the saved results. The source lowercases each sentence and constructs the vocabulary and CBOW examples from the complete corpus.

## Standard CBOW training

Run from the project root after setting `NLTK_DATA` as above. The script writes `cbow.vec` in its working directory. Use a new directory so the submitted model remains intact:

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p reproductions/standard_training
(cd reproductions/standard_training && python ../../src/cbow_mps.py)
```

The architecture and settings are 64 embedding dimensions, two context words on each side, batch size 1024, 10 epochs, Adam at 0.001, NLLLoss, and minimum frequency 1. The standard upstream/MPS training source did not set a random seed, so a rerun need not reproduce the saved vector byte-for-byte. The submitted run's full log, configuration and per-epoch losses are in `outputs/formal_training/`.

## Three evaluations and unified pipeline

Run these commands from the project root. Each output path below is new; none overwrites submitted results.

```sh
mkdir -p reproductions
python src/evaluate_knn.py \
  --vector-path outputs/formal_training/cbow.vec \
  --output-dir reproductions/knn --seed 225040087 \
  --expected-vector-sha256 b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036

python src/evaluate_simlex.py \
  --vector-path outputs/formal_training/cbow.vec \
  --data-path materials/04_evaluation_data/simlex-999.txt \
  --output-dir reproductions/simlex --seed 225040087 \
  --expected-vector-sha256 b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036

python src/evaluate_analogy.py \
  --vector-path outputs/formal_training/cbow.vec \
  --data-path 'materials/04_evaluation_data/analogical reasoning task.txt' \
  --output-dir reproductions/analogy --seed 225040087 \
  --expected-vector-sha256 b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036
```

The unified entry runs the same three accepted scripts and creates independent `knn/`, `simlex/`, and `analogy/` subdirectories:

```sh
python src/evaluate_all.py \
  --vector-path outputs/formal_training/cbow.vec \
  --output-dir reproductions/unified_baseline \
  --model-name cbow_10epoch_recheck --seed 225040087 \
  --expected-sha256 b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036
```

For input and command checks without evaluation, add `--dry-run` and use an unused output path. The saved original results are in `outputs/knn/`, `outputs/simlex/`, and `outputs/analogy/`; each contains full CSV/JSON results, sampling records, logs, and its required figures.

## Extended epoch experiment

To start a **new** continuous training trajectory with the same planned configuration, from the project root:

```sh
export NLTK_DATA="$(pwd)/data/nltk_data"
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONNOUSERSITE=1
python src/train_cbow_experiment.py \
  --max-epochs 30 --min-epochs 15 --seed 42 \
  --relative-min-delta 0.005 --patience 3 \
  --checkpoint-epochs 10,15,20,25,30 \
  --output-dir reproductions/epoch_training
```

The saved run stopped at E29 because three consecutive relative mean-batch-loss improvements fell below 0.5%. Its actual checkpoints and vectors are under `outputs/epoch_experiment/epoch_{10,15,20,25,29}/`; each has a separate `evaluation/` directory. To evaluate a saved epoch vector in a new directory, for example E29:

```sh
python src/evaluate_all.py \
  --vector-path outputs/epoch_experiment/epoch_29/cbow.vec \
  --output-dir reproductions/epoch_29_evaluation \
  --model-name cbow_seed42_E29 --seed 225040087 \
  --expected-sha256 a001d3cf9e8254ffc1f1a6661b7307f4d07b2c09965f067840ddbc2d0bcd3c7c \
  --reference-run outputs/epoch_experiment/epoch_10/evaluation
```

Use the other vector hashes from `checkpoint_manifest.json` for E10/E15/E20/E25. The original five-run orchestration and comparison-generation code is in `outputs/epoch_experiment/comparison/`; it protects its existing result directories from replacement. `epoch_comparison.csv`, `category_comparison.csv`, the case tables, six PNG figures and `experiment_analysis.md` provide the complete comparison. Saved training and evaluation records may contain absolute paths from the capture-time Mac; the commands above derive data paths from the extracted project root.

## Saved results

| Run | KNN mean cosine (valid queries) | SimLex Spearman (valid pairs) | Analogy Top-1 (valid questions) |
| --- | ---: | ---: | ---: |
| Original 10-epoch model | 0.490073 (49/50) | 0.056712 (680/999) | 36/8,591 = 0.4190% (8,591/19,544 covered) |
| Seeded E10 | 0.492486 | 0.094645 | 44/8,591 = 0.5122% |
| Seeded E15 | 0.505528 | 0.109856 | 89/8,591 = 1.0360% |
| Seeded E20 | 0.513404 | 0.118914 | 111/8,591 = 1.2920% |
| Seeded E25 | 0.517549 | 0.124439 | 146/8,591 = 1.6995% |
| Seeded E29 | 0.518957 | 0.125883 | 152/8,591 = 1.7693% |

All seeded checkpoints share the same vocabulary and evaluation coverage. E29 has the best observed overall KNN, SimLex and analogy scores among these five points, while semantic analogy accuracy peaks at E25. These are results from one training trajectory, not a cross-seed stability claim. The original unseeded 10-epoch model is historical context rather than a strict control for the seeded run.

## Source attribution

The unchanged `src/cbow.py`, `src/utils.py`, and `src/vocab.py` came from [HIT-SCIR/plm-nlp-code](https://github.com/HIT-SCIR/plm-nlp-code), commit `38be3678a73e9f3966bc1b588b7f22b8e0040eec` (`chp5/`). The upstream Apache License 2.0 is preserved in `src/LICENSE`; file hashes and the MPS adaptation note are in `src/SOURCE_PROVENANCE.md` and `outputs/formal_training/source_changes.md`. Evaluation code and the epoch extension were added for this project. The instructor's `evaluateCD.py` is preserved only because its ordered 50-word list is a runtime evaluation input.
