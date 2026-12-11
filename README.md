# Feature Selection: Forward Selection with Random Forest

This project adapts the supplied `ForwardFeatureSelection.ipynb`. It uses sequential forward feature selection to choose five features for a Random Forest classifier, then compares a model trained on those five features with the same model trained on all 30 features.

## Dataset

The original notebook expected `data cancer.csv` in the owner's Google Drive. This project instead uses scikit-learn's bundled copy of the Wisconsin Diagnostic Breast Cancer dataset, so it runs without a private Drive file or a separate dataset download. The 569-row dataset has the same 30 measurement fields. Labels follow the original notebook's convention: **0 = benign (B)** and **1 = malignant (M)**.

## Method

1. Split the data into 75% training and 25% holdout data, stratified by diagnosis.
2. Run forward selection over the 30 input features. At each step, five-fold stratified cross-validation and accuracy scoring choose the next feature, using a fixed-seed 30-tree Random Forest scorer to keep this repeated search practical.
3. Fit two final 1,000-tree Random Forest models (`max_depth=4`, fixed random seed): one on the selected features and one on all features.
4. Compare training and holdout accuracy and balanced accuracy. Feature selection uses only the training split; the holdout split is reserved for the final comparison.

The fixed random seed makes the selected subset and scores reproducible. Balanced accuracy is included because the dataset has more benign than malignant samples. Selecting fewer features can improve simplicity, but it does not guarantee better holdout performance.

## Recorded run

With the included defaults, the selected features were `smoothness_mean`, `texture_worst`, `perimeter_worst`, `smoothness_worst`, and `concavity_worst`. On the held-out split, the five-feature model scored **97.2% accuracy** and **96.2% balanced accuracy**; the all-feature model scored **95.8%** and **94.3%**, respectively. These are one seeded holdout comparison, not a guarantee of performance on new data.

![Holdout score comparison](results/holdout_comparison.png)

## Run locally

```bash
python -m pip install -r requirements.txt
python feature_selection.py
```

Choose a different subset size or output directory:

```bash
python feature_selection.py --features 5 --random-state 42 --output-dir results
```

The run writes `metrics.json`, `selected_features.csv`, and `holdout_comparison.png` into `results/`.

## Notebook

The executed notebook is `feature_selection.ipynb`. Once published in the `kiarocky/Feature-Selection` repository, it can be opened in [Google Colab](https://colab.research.google.com/github/kiarocky/Feature-Selection/blob/main/feature_selection.ipynb).
