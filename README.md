# Localization of Epileptic Seizures from sEEG with Classic Machine Learning

**CSC 667 – Introduction to Machine Learning · Louisiana State University Shreveport · Fall 2026**

**Team:** Md Mostafijur Rahman (models 1–5) · Morris Boadu (models 6–10)
**Faculty mentor:** Dr. Subhajit Chakrabarty

This project predicts which **stereo-EEG (sEEG) channels belong to the seizure onset zone (SOZ)**, the brain area where seizures start and the main target of epilepsy surgery. For every bipolar sEEG channel in every recorded seizure, a classifier outputs **P(SOZ)**. Averaging that probability over a patient's seizures gives an **epileptogenic-zone (EZ) map** that a clinician can review.

> This project is a teaching and research tool. It is **not** a medical device and must not be used for clinical decisions.

---

## Highlights

| | |
|---|---|
| **Dataset** | HUP iEEG Epilepsy Dataset – OpenNeuro [ds004100 v1.1.3](https://openneuro.org/datasets/ds004100/versions/1.1.3) |
| **Cohort** | 35 sEEG patients (19 seizure-free, 16 not), 133 seizures |
| **Samples** | 13,493 channel × seizure samples, 1,461 SOZ (10.8%) |
| **Features** | 18 per sample: onset-vs-baseline band power (δ … high-γ), line length, energy ratio, onset delay, plus within-seizure z-scores |
| **Imbalance** | SMOTE-Tomek, applied **inside training folds only** |
| **Validation** | Leave-one-patient-out (35 rounds) with nested, patient-grouped grid search |
| **Models** | 10 classic classifiers on the same pipeline and folds |

### Results on 35 unseen patients

| Model | ROC-AUC | Balanced acc. | Sensitivity | Specificity |
|---|---|---|---|---|
| Gradient Boosting | **0.775** | **71.6%** | 68.2% | 74.9% |
| Random Forest | 0.774 | 70.8% | 68.5% | 73.0% |
| AdaBoost | 0.770 | 71.3% | 65.2% | 77.3% |
| Extra Trees | 0.752 | 70.7% | 62.3% | 79.0% |
| Logistic Regression | 0.748 | 70.2% | 60.8% | 79.5% |
| K-Nearest Neighbors | 0.748 | 69.8% | 66.2% | 73.5% |
| LDA | 0.744 | 70.4% | 61.7% | 79.0% |
| Gaussian Naive Bayes | 0.736 | 70.3% | 59.9% | 80.6% |
| Decision Tree | 0.732 | 68.9% | 65.1% | 72.7% |
| SVM (RBF, Nyström) | 0.724 | 70.0% | 61.5% | 78.4% |
| *Chance* | *0.500* | *50.0%* | – | – |

**Logistic Regression in detail:** PR-AUC 0.370 (chance 0.108), median per-patient ROC-AUC 0.862, median channel-level ROC-AUC 0.891, permutation test p = 0.010 (100 shuffles).

---

## Pipeline

```
1 Acquire  →  2 Clean  →  3 Re-reference  →  4 Features  →  5 Balance  →  6 Model
35 sEEG      notch 60/120/   bipolar pairs    18 onset-vs-     SMOTE-Tomek   classifier,
patients     180 Hz, 0.5 Hz  per electrode    baseline         (train folds  leave-one-
             high-pass, bad  shaft            features         only)         patient-out
             channels out
```

- **Onset window:** 0 to +10 s after the clinician-marked seizure onset
- **Baseline window:** −60 to −10 s before onset
- **Label:** a bipolar pair is SOZ if either contact is marked `soz` in `channels.tsv`
- **Decision threshold:** chosen on out-of-fold training predictions (Youden's J)

---

## Repository structure

```
├── CSC667_LogReg_SOZ_SEEG_final.ipynb     # Model 1 – Logistic Regression (full pipeline + figures)
├── CSC667_LDA_SOZ_SEEG.ipynb              # Model 2
├── CSC667_GaussianNB_SOZ_SEEG.ipynb       # Model 3
├── CSC667_KNN_SOZ_SEEG.ipynb              # Model 4
├── CSC667_SVM_SOZ_SEEG.ipynb              # Model 5
├── ...                                    # Models 6–10 (tree-based models)
├── requirements.txt
├── docs/
│   ├── CSC667_Final_Report_SOZ_sEEG_Rahman_Boadu.pdf
│   └── CSC667_Final_Presentation_SOZ_sEEG_Rahman_Boadu.pptx
└── outputs/                               # created by the notebooks (tables + figures)
```

> Edit the file names above so they match what you actually upload.

The dataset is **not** included in this repository (≈ 6 GB). Download it from OpenNeuro as described below.

---

## Quick start (Windows, no programming experience needed)

### 1. Install the tools (once)
1. **Python 3.11** – download the 64-bit installer from [python.org](https://www.python.org/downloads/windows/). On the first screen tick **"Add python.exe to PATH"**, then click **Install Now**. Check it in PowerShell:
   ```powershell
   py --version
   ```
2. **VS Code** – install from [code.visualstudio.com](https://code.visualstudio.com/), then add the **Python** and **Jupyter** extensions (Microsoft) from the Extensions panel (`Ctrl+Shift+X`).

### 2. Get the code
Click **Code → Download ZIP** on this page and unzip it to `D:\CSC667\seeg-ez`, or:
```powershell
git clone https://github.com/<your-username>/<your-repo>.git D:\CSC667\seeg-ez
```

### 3. Get the data
Download the full dataset from <https://openneuro.org/datasets/ds004100/versions/1.1.3> into `D:\OpenNuro\ds004100`. The folder must contain `participants.tsv` and the `sub-HUP…` folders.

Alternatively, with the OpenNeuro command-line client:
```powershell
pip install openneuro-py
openneuro-py download --dataset ds004100 --tag 1.1.3 --target-dir D:\OpenNuro\ds004100
```

### 4. Create the environment and install libraries
In VS Code, choose **File → Open Folder** → `D:\CSC667\seeg-ez`, then open **Terminal → New Terminal**:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name seeg-ez --display-name "Python 3.11 (seeg-ez)"
```
If PowerShell says *"running scripts is disabled on this system"*, run this once and then activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 5. Run
1. Open `CSC667_LogReg_SOZ_SEEG_final.ipynb`.
2. Click **Select Kernel** (top right) → **.venv** or **Python 3.11 (seeg-ez)**.
3. If your folders are different, edit `PROJECT_DIR` and `DATA_DIR` in the first code cell (Part 1).
4. Click **Run All**.

**Run time:** about 10–20 minutes for features and model on a normal laptop, plus about 50 minutes for the permutation test. Later runs reuse the cached feature table (`outputs/features_taskA.csv`) and are faster.

---

## Settings you can change (Part 1 of the notebook)

| Setting | Default | Meaning |
|---|---|---|
| `PROJECT_DIR` | `D:\CSC667\seeg-ez` | Code and outputs folder |
| `DATA_DIR` | `D:\OpenNuro\ds004100` | Dataset folder |
| `USE_ALL_SEEG` | `True` | `True` = all 35 eligible sEEG patients; `False` = 12-patient pilot (faster) |
| `MIN_SFREQ` | `500` | Recordings below this sampling rate (Hz) are excluded |
| `RUN_PERMUTATION_TEST` | `True` | Set `False` to skip the slowest step |
| `N_JOBS` | `-1` | CPU cores to use; set `1` if your laptop runs out of memory |
| `FORCE_REBUILD_FEATURES` | `False` | `True` = recompute features instead of using the cache |

Environment-variable overrides: `SEEG_PROJECT_DIR`, `DS004100_DIR`, `PILOT_SUBJECTS` (e.g. `HUP116,HUP060`).

---

## Outputs

After a run, the `outputs/` folder contains:

| File | Content |
|---|---|
| `features_taskA.csv` | Feature table: one row per bipolar channel per seizure |
| `logreg_predictions.csv` | P(SOZ) and predicted label for every held-out sample |
| `logreg_ez_scores.csv` | One EZ score per channel (mean P(SOZ) over seizures) |
| `logreg_roc_pr_cm.png` | ROC curve, precision–recall curve and confusion matrix |

The notebook also draws raw and cleaned sEEG traces, power spectra, line-length heatmaps, feature boxplots, PCA / k-means plots, per-patient AUC bars, EZ maps, a resection-overlap plot, model coefficients and the permutation-test histogram.

---

## Running the other models

All model notebooks share the same data, features, folds and evaluation. Only `make_model()` and `PARAM_GRID` change:

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis   # model 2
from sklearn.naive_bayes import GaussianNB                             # model 3
from sklearn.neighbors import KNeighborsClassifier                     # model 4
from sklearn.svm import SVC                                            # model 5
from sklearn.tree import DecisionTreeClassifier                        # model 6
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, AdaBoostClassifier)  # models 7–10
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Data folder not found or incomplete` | Point `DATA_DIR` to the folder that contains `participants.tsv` |
| `PLACEHOLDER FILES` in the data check | Some `.edf` files were not fully downloaded; download those patients again |
| Kernel not listed in VS Code | `Ctrl+Shift+P` → **Developer: Reload Window** |
| Out of memory | Set `N_JOBS = 1` in Part 1 |
| `.venv` ended up inside `.venv` | Delete it (`Remove-Item -Recurse -Force .venv`) and recreate it from `D:\CSC667\seeg-ez` |

---

## Limitations

- 35 patients from a single centre; results may not transfer to other hospitals or recording systems.
- SOZ labels are clinician annotations and may be incomplete, especially in patients who were not seizure-free.
- Precision is about 25%, so the output is a **ranking aid**, not a decision.
- Features use a fixed 10 s onset window and ignore interictal activity and spatial context.

---

## Requirements

Python 3.11 (3.12 also works) and the packages in `requirements.txt`:

```
mne
numpy
scipy
pandas
scikit-learn
imbalanced-learn
matplotlib
seaborn
ipykernel
```

Tested with MNE 1.13.2, scikit-learn 1.9.1 and imbalanced-learn 0.14.2.

---

## Citation

If you use this code, please cite the dataset and the related work:

- J. M. Bernabei *et al.*, "Normative intracranial EEG maps epileptogenic tissues in focal epilepsy," *Brain*, vol. 145, no. 6, pp. 1949–1961, 2022.
- HUP iEEG Epilepsy Dataset, OpenNeuro ds004100, v1.1.3. <https://openneuro.org/datasets/ds004100/versions/1.1.3>
- F. Bartolomei, P. Chauvel, and F. Wendling, "Epileptogenicity of brain structures in human temporal lobe epilepsy," *Brain*, vol. 131, no. 7, pp. 1818–1830, 2008.
- S. Balaji and K. K. Parhi, "Seizure onset zone (SoZ) identification from interictal intracranial electroencephalogram," *Sci. Rep.*, vol. 15, Art. no. 40067, 2025.

---

## Acknowledgments

We thank the authors of the HUP iEEG dataset and the Hospital of the University of Pennsylvania for making the data public on OpenNeuro, and Dr. Subhajit Chakrabarty for guidance throughout CSC 667.

## License

Code: MIT License (add a `LICENSE` file). The dataset keeps its own OpenNeuro license (CC0).
