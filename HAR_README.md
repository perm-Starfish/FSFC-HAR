# UCI HAR: FSFC Feature Selection and Classification Experiments

This project applies FSFC (Feature Selection for Functional Classification) to binary classification of upstairs versus downstairs activities in UCI HAR, comparing predictive performance and computational cost when retaining all signals versus selecting a subset of channels.

## 1. Experiment Overview

| Stage | Description | Entry point | Output directory |
| --- | --- | --- | --- |
| Data preparation | Load inertial signals, filter activities, and create subject-grouped splits | [prepare_har.py](./prepare_har.py) | [results/har/](./results/har/) |
| Base experiments | FPCA + Logistic Regression, FPCA + SVM, FSFC, and FSFC + SVM | [run_har.py](./run_har.py) | [formal/](./results/har/formal/) |
| Raw SVM extension | Standardize raw curves without FPCA | [run_raw_svm.py](./run_raw_svm.py) | [extended/](./results/har/extended/) |
| FPCA optimization | Higher FPCA dimensions and three-fold subject-grouped CV | [optimize_har.py](./optimize_har.py) | [optimization/](./results/har/optimization/) |
| Temporal models | LSTM and FSFC + LSTM with three training seeds | [run_lstm_har.py](./run_lstm_har.py) | [lstm/](./results/har/lstm/) |
| Base result plots | Generate comparison plots and confusion matrices from result files | [plot_results.py](./plot_results.py) | Specified by `--results` |

FSFC selects entire signal channels, not individual time points. FSFC + SVM trains an SVM on the FPCA scores of the selected channels. LSTM retains the 128-point time axis; FPCA is used only for its FSFC selector.

## 2. Environment and Data

### Python Environment

Run the following commands in **Anaconda Prompt (cmd syntax)** from the project root. If using a worktree, replace the path below with that worktree's root directory.

```bat
rem If the fsfc environment already exists, simply activate it
conda activate fsfc
cd /d C:\Users\ASUS\funGCN
```

If the environment has not been created, use the following installation procedure:

```bat
rem Create an isolated environment and install the local code from the current checkout
conda create -n fsfc python=3.12 -y
conda activate fsfc
python -m pip install -e .
python -m pip install joblib threadpoolctl
python -m pip check
```

The main dependencies are NumPy, SciPy, pandas, scikit-learn, Matplotlib, joblib, threadpoolctl, and PyTorch for LSTM. See [setup.py](./setup.py) for package requirements.

[requirements-lock.txt](./requirements-lock.txt) records versions from an existing environment and includes an editable installation entry pointing to an IBM upstream commit. It does not guarantee cross-platform installation; installing it directly may use the upstream version instead of this project's local modifications. To reproduce existing results, also consult the environment information saved at each stage, such as [formal/environment.json](./results/har/formal/environment.json). The general installation procedure above does not guarantee identical numerical results or runtimes.

### UCI HAR Data Location

Obtain and extract the UCI HAR Dataset yourself; the preparation script does not download it automatically. The default location is [data/UCI HAR Dataset/](<./data/UCI HAR Dataset/>), which should contain:

```text
data/UCI HAR Dataset/
  activity_labels.txt
  train/
    y_train.txt
    subject_train.txt
    Inertial Signals/     # Nine *_train.txt signal files
  test/
    y_test.txt
    subject_test.txt
    Inertial Signals/     # Nine *_test.txt signal files
```

If the data is stored elsewhere, use `--data-dir` during data preparation. For example:

```bat
rem Specify an external data directory and generate prepared.npz for subsequent scripts
python prepare_har.py --data-dir "D:\datasets\UCI HAR Dataset"
```

## 3. Execution Steps

**Execution order: data preparation → base experiments → Raw SVM → FPCA optimization → LSTM.**

Rerunning a stage with the same output path may overwrite its outputs. To preserve published results, back up the output directory first. `--smoke` checks the workflow with reduced data or search sizes; it does not replace a full experiment and does not imply that test data will never be read or evaluated.

### 3.1 Data Preparation and Base Experiments

```bat
rem Generate data arrays, split manifests, and a data summary
python prepare_har.py

rem Check the reduced-scale FSFC workflow, then run the full search and refit
python run_har.py --smoke
python run_har.py

rem Generate plots from the full experiment results
python plot_results.py --results results/har/formal
```

### 3.2 Raw SVM Baseline

This stage requires the completed full base experiments. It combines the existing model results with the new Raw SVM results without retraining the existing models.

```bat
rem Requires prepared.npz and formal outputs; run_har.py --smoke alone is insufficient
python run_raw_svm.py --smoke
python run_raw_svm.py
python plot_results.py --results results/har/extended
```

### 3.3 Higher-Dimensional FPCA Optimization

```bat
rem Smoke and full experiments write to optimization_smoke and optimization, respectively
python optimize_har.py --smoke
python optimize_har.py
```

This script generates its own plots. The full search uses `k ∈ {8,16,24,32}`, SVM `C ∈ {0.1,1,10}`, and `gamma=scale`; FSFC fixes `alpha=0.8` and `c_lam=0.01`. Models are selected by mean validation macro-F1 across three folds, then retrained on the complete official training set.

### 3.4 LSTM Comparison

Complete the preceding full experiment stages first, especially [optimization/cv_manifest.csv](./results/har/optimization/cv_manifest.csv) and [optimization/best_cv.json](./results/har/optimization/best_cv.json). LSTM reuses their folds and standalone FSFC settings; optimization smoke outputs alone are insufficient.

```bat
rem Check the LSTM workflow, then run full CV and retraining with three seeds
python run_lstm_har.py --smoke
python run_lstm_har.py
```

This script generates comparison plots, learning curves, and confusion matrices. The model is a standard two-layer PyTorch LSTM with 50 hidden units per layer, batch size 32, Adam, deterministic CPU algorithms, and gradient clipping with norm 1. Full CV compares learning rates of 0.001 and 0.003, with a maximum of 60 epochs and early stopping based on validation macro-F1 with patience 8. After selecting the learning rate, the median of the best epochs across the three folds determines the final training duration, followed by retraining with seeds 54, 55, and 56. Test data is not used to determine when to stop training.

### 3.5 Using a Different Output Root

Data preparation, base experiments, and Raw SVM support `--output`, which must be specified consistently:

```bat
rem Preserve the original results by writing these three stages to a different root
python prepare_har.py --output results/har_second
python run_har.py --output results/har_second
python run_raw_svm.py --output results/har_second
python plot_results.py --results results/har_second/extended
```

The FPCA optimization and LSTM scripts currently read and write only under [results/har/](./results/har/). They support only `--smoke` and do not provide an `--output` option.

## 4. Data and Evaluation Design

Each observation contains 9 channels with 128 points per channel. The precomputed 561-dimensional HAR features are not used. The channels are `body_acc_{x,y,z}`, `body_gyro_{x,y,z}`, and `total_acc_{x,y,z}`; the array shape is `(samples, 9, 128)`.

| Base experiment split | Windows | Upstairs | Downstairs | Subjects |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,485 | 776 | 709 | 15 |
| Validation | 574 | 297 | 277 | 6 |
| Official test | 891 | 471 | 420 | 9 |

- Official activity 2 (upstairs) is encoded as 1, and activity 3 (downstairs) as 0; DAL uses `2 * label - 1`.
- The base experiments split the official training set using `GroupShuffleSplit(test_size=0.25)` with seed 54. Training, validation, and test subjects do not overlap.
- FPCA optimization and LSTM instead use three-fold CV over the 21 subjects in the official training set, with 14 training subjects and 7 validation subjects per fold. This differs from the single holdout split in the table above.
- Standardization, FPCA, and FSFC channel selection are fitted only on the training data for the current split, then applied to validation/test data. After selecting the settings, they are refitted on the complete official training set (2,059 observations).
- FPCA uses eigendecomposition of each channel's training data. FSFC uses the official DAL solver and SOFT adaptive reweighting. Failed or degenerate candidates are recorded and excluded without relaxing convergence thresholds.

See [data_summary.json](./results/har/data_summary.json) and [split_manifest.csv](./results/har/split_manifest.csv) for source data hashes, labels, and subject lists.

## 5. Saved Experiment Results

The following summarizes existing result files; these experiments were not rerun for this documentation update.

### Base Experiments and Raw SVM Extension

Source: [extended/results.csv](./results/har/extended/results.csv).

| Method | Test accuracy | Test macro-F1 | Channels | Final pipeline (seconds) |
| --- | ---: | ---: | ---: | ---: |
| Raw SVM | 0.9562 | 0.9562 | 9 | 1.639 |
| Logistic Regression (FPCA) | 0.7284 | 0.7275 | 9 | 0.406 |
| FPCA + SVM | 0.9405 | 0.9404 | 9 | 0.454 |
| FSFC | 0.7183 | 0.7183 | 7 | 7.940 |
| FSFC + SVM | 0.9248 | 0.9247 | 7 | 8.031 |

The FPCA methods selected `k=8` per channel. FSFC + SVM reduces the channel count by 22.2%, but its macro-F1 is approximately 1.58 percentage points lower than all-channel FPCA + SVM, and it does not reduce total computation time.

### Higher-Dimensional FPCA Optimization

Source: [optimization/results.csv](./results/har/optimization/results.csv).

| Method | k / SVM C | CV macro-F1 ± SD | Test accuracy | Test macro-F1 | Channels | Final pipeline (seconds) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FPCA + SVM | 24 / 10 | 0.9866 ± 0.0160 | 0.9551 | 0.9550 | 9 | 0.503 |
| FSFC | 16 / — | 0.7687 ± 0.0464 | 0.7026 | 0.7006 | 7 | 12.532 |
| FSFC + SVM | 32 / 10 | 0.9833 ± 0.0159 | 0.9506 | 0.9505 | 8 | 20.130 |

Here, SD is the population standard deviation across the three folds. One FSFC fold with `k=24` failed the convergence checks, so configurations depending on that selector were excluded. See [fold_diagnostics.json](./results/har/optimization/fold_diagnostics.json).

### LSTM (Temporal HAR Adaptation)

Sources: [lstm/results.csv](./results/har/lstm/results.csv) and [results_by_seed.csv](./results/har/lstm/results_by_seed.csv).

| Method | Test accuracy mean ± SD | Test macro-F1 mean ± SD | Channels | LR / epochs | Mean final pipeline (seconds) |
| --- | --- | --- | ---: | --- | ---: |
| LSTM | 0.9596 ± 0.0090 | 0.9594 ± 0.0092 | 9 | 0.003 / 6 | 11.270 |
| FSFC + LSTM | 0.9574 ± 0.0195 | 0.9572 ± 0.0195 | 7 | 0.003 / 8 | 26.743 |

Here, SD is the population standard deviation across three training seeds, not a confidence interval or a CV fold standard deviation. The seed-specific macro-F1 for FSFC + LSTM ranges from approximately 0.9360 to 0.9831; reporting only the best run would be inappropriate. Both models take standardized temporal curves as input. This is not a component-by-component reproduction of the original paper's FPC-input, ReLU r-LSTM.

## 6. Outputs and Verification

| File/directory | Purpose |
| --- | --- |
| [prepared.npz](./results/har/prepared.npz) | Curves, labels, subjects, and split indices generated by data preparation |
| [formal/](./results/har/formal/) | Results, models, predictions, and search logs for the initial four methods |
| [extended/](./results/har/extended/) | Combined comparison of Raw SVM and the original methods |
| [optimization/](./results/har/optimization/) | Three-fold CV, best parameters, fold diagnostics, and higher-dimensional results |
| [lstm/](./results/har/lstm/) | CV, per-seed results, learning curves, and models |
| [formal/verification.json](./results/har/formal/verification.json) | Split checks, prediction consistency after model reloading, and related verification |
| [optimization/verification.json](./results/har/optimization/verification.json) | Verification of optimization experiment results |
| [lstm/verification.json](./results/har/lstm/verification.json) | Verification of LSTM experiment results |

Each stage's result directory contains the applicable search logs, best settings, predictions, and environment information. Interpret numerical results alongside files from the same stage. SVM decision scores are not probabilities.

## 7. Troubleshooting and Interpretation Limits

- **Input data not found**: Confirm that the working directory is the project root and that extraction did not introduce an extra directory level, or use `--data-dir`.
- **prepared.npz not found**: Run data preparation first. **formal/optimization files not found**: Complete the full stages in the order given in Section 3; smoke runs cannot replace them.
- **Missing packages**: Confirm that the active environment is the one where dependencies were installed, and check it with `python -m pip check`.
- **FSFC convergence failure**: Inspect the search/fold diagnostics for that stage first; do not treat failed candidates as valid results. See [official_local_changes.patch](./results/har/formal/official_local_changes.patch) for existing SciPy compatibility modifications.
- **Timing comparisons**: Final pipeline time includes preprocessing, model training, and test prediction; FSFC pipeline time includes the selector cost. Hyperparameter search is excluded. Raw SVM was timed in a later execution, and LSTM timings are averages across three seeds. These are not repeated benchmarks under identical conditions.
- **Exploratory nature**: Raw SVM, higher-dimensional FPCA, and LSTM were added after inspecting early test results. Although settings were selected using validation/CV, these should not be described as fresh, untouched confirmatory tests.
- **Scope of conclusions**: There are only nine functional variables; windows overlap, and the test set contains only nine subjects. Validation designs and search spaces differ across stages, so historical improvements should not be attributed solely to k. No claims of statistical superiority, equivalence, or non-inferiority are made. Removing signal channels does not imply that an equal number of physical sensors can be removed.

## 8. References

- Boschi et al. (2024), *A New Computationally Efficient Algorithm to solve Feature Selection for Functional Data Classification in High-dimensional Spaces*, ICML/PMLR 235:4383–4402: [paper page](https://proceedings.mlr.press/v235/boschi24a.html).
- Upstream code: [IBM/funGCN](https://github.com/IBM/funGCN). This project reuses its FPCA/DAL core but uses its own subject-grouped HAR evaluation and extended experiment design.
