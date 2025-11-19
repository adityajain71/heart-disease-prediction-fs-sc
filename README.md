# Heart Disease Prediction (Feature Selection + Scaling)

This repository contains a small experiment comparing baseline classification models (Stage A) with improved pipelines that apply feature scaling and feature selection (Stage B).

## Contents
- `code/StageA_Baseline.py` — baseline models trained on raw features
- `code/StageB_FS_SC_Improved.py` — pipelines with scaling & feature selection (LR, KNN) and model comparison
- `data/heart.csv` — dataset used for experiments
- `outputs/` — generated artifacts (accuracy CSV, confusion matrix images, summary)

## Requirements
- Python 3.8+ (this project was tested with Python 3.13)
- Main libraries: `numpy`, `pandas`, `scikit-learn`, `seaborn`, `matplotlib`

You can install the core packages with:

```powershell
# from project root (Windows PowerShell)
C:/Users/adity/AppData/Local/Programs/Python/Python313/python.exe -m pip install numpy pandas scikit-learn seaborn matplotlib
```

Or install from `requirements.txt` if you keep one updated.

## Running

From the project root run (PowerShell):

```powershell
# Stage A: baseline
C:/Users/adity/AppData/Local/Programs/Python/Python313/python.exe .\code\StageA_Baseline.py

# Stage B: scaling + feature selection (improved)
C:/Users/adity/AppData/Local/Programs/Python/Python313/python.exe .\code\StageB_FS_SC_Improved.py
```

Both scripts will write outputs into the `outputs/` folder:
- `accuracy_comparison.csv` — CSV comparing Stage A vs Stage B accuracies
- `RESULTS_SUMMARY.md` — human-readable summary (already present)
- `stageA_confusion_*.png`, `stageB_confusion_*.png` — confusion matrices for models

## Notes
- The Stage B script selects an optimal number of features (`k`) for Logistic Regression and KNN via cross-validation, then reports test accuracy.
- Decision Tree and Random Forest are left unscaled (trees are scale-invariant).

## GitHub
This project was pushed to branch `upload-from-local-20251119` on your repository:

https://github.com/adityajain71/heart-disease-prediction-fs-sc

## Next steps (suggested)
- Add a `.gitignore` (Python standard)
- Add a small `README` badge or CI to run tests
- Add hyperparameter tuning and ROC plots to `outputs/`

---
Generated on November 19, 2025
