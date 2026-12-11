"""Forward feature selection for the Wisconsin Diagnostic Breast Cancer dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

RANDOM_STATE = 42
N_SELECTED_FEATURES = 5


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load sklearn's bundled WDBC data and match the source notebook's labels.

    The source file used ``B -> 0`` and ``M -> 1``. scikit-learn stores
    ``malignant -> 0`` and ``benign -> 1``, so invert its target to retain the
    original meaning: 0 is benign, 1 is malignant.
    """
    bunch = load_breast_cancer(as_frame=True)
    raw_names = list(bunch.feature_names)
    canonical_names = []
    for name in raw_names:
        parts = name.split()
        if parts[0] == "mean":
            canonical_names.append("_".join(parts[1:] + ["mean"]))
        elif parts[0] == "worst":
            canonical_names.append("_".join(parts[1:] + ["worst"]))
        elif parts[-1] == "error":
            canonical_names.append("_".join(parts[:-1] + ["se"]))
        else:
            raise ValueError(f"Unexpected feature name from dataset: {name}")

    X = bunch.data.copy()
    X.columns = canonical_names
    y = pd.Series(1 - bunch.target, name="diagnosis", index=X.index, dtype=int)
    return X, y


def run_experiment(
    n_selected_features: int = N_SELECTED_FEATURES,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Select features on training data, then compare holdout performance.

    Feature selection uses five-fold stratified cross-validation on the
    training split only. The test split is held out until final evaluation.
    """
    X, y = load_dataset()
    if not 1 <= n_selected_features <= X.shape[1]:
        raise ValueError(f"n_selected_features must be between 1 and {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    selector = SequentialFeatureSelector(
        RandomForestClassifier(n_estimators=30, random_state=random_state, n_jobs=1),
        n_features_to_select=n_selected_features,
        direction="forward",
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
    )
    selector.fit(X_train, y_train)
    selected_features = list(X.columns[selector.get_support()])

    selected_model = RandomForestClassifier(
        n_estimators=1000, random_state=random_state, max_depth=4, n_jobs=-1
    )
    selected_model.fit(X_train[selected_features], y_train)
    full_model = RandomForestClassifier(
        n_estimators=1000, random_state=random_state, max_depth=4, n_jobs=-1
    )
    full_model.fit(X_train, y_train)

    def metrics(model: RandomForestClassifier, train_x: pd.DataFrame, test_x: pd.DataFrame):
        train_pred = model.predict(train_x)
        test_pred = model.predict(test_x)
        return {
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "train_balanced_accuracy": float(balanced_accuracy_score(y_train, train_pred)),
            "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        }

    return {
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "selected_features": selected_features,
        "selected_metrics": metrics(selected_model, X_train[selected_features], X_test[selected_features]),
        "all_features_metrics": metrics(full_model, X_train, X_test),
        "random_state": random_state,
        "n_selected_features": n_selected_features,
        "cv_splits": cv.get_n_splits(),
    }


def save_results(result: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    metrics = {
        "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn bundled copy)",
        "n_samples": int(result["X"].shape[0]),
        "n_features_total": int(result["X"].shape[1]),
        "n_selected_features": result["n_selected_features"],
        "selected_features": result["selected_features"],
        "test_size": 0.25,
        "stratified_split": True,
        "random_state": result["random_state"],
        "selection_cv_folds": result["cv_splits"],
        "selection_scoring": "accuracy",
        "selection_estimator": {
            "name": "RandomForestClassifier",
            "n_estimators": 30,
            "random_state": result["random_state"],
        },
        "final_estimator": {
            "name": "RandomForestClassifier",
            "n_estimators": 1000,
            "max_depth": 4,
            "random_state": result["random_state"],
        },
        "label_mapping": {"0": "benign (B)", "1": "malignant (M)"},
        "selected_features_model": result["selected_metrics"],
        "all_features_model": result["all_features_metrics"],
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"selected_feature": result["selected_features"]}).to_csv(
        output / "selected_features.csv", index=False
    )

    labels = [f"{len(result['selected_features'])} selected features", "All 30 features"]
    accuracy_values = [
        result["selected_metrics"]["test_accuracy"],
        result["all_features_metrics"]["test_accuracy"],
    ]
    balanced_values = [
        result["selected_metrics"]["test_balanced_accuracy"],
        result["all_features_metrics"]["test_balanced_accuracy"],
    ]
    positions = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars_a = ax.bar(positions - width / 2, accuracy_values, width, label="Accuracy", color="#277da1")
    bars_b = ax.bar(positions + width / 2, balanced_values, width, label="Balanced accuracy", color="#f9844a")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Holdout score")
    ax.set_title("Random Forest: selected features vs. all features")
    ax.set_xticks(positions, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    ax.bar_label(bars_a, fmt="%.3f", padding=3)
    ax.bar_label(bars_b, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(output / "holdout_comparison.png", dpi=160)
    plt.close(fig)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=N_SELECTED_FEATURES)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    result = run_experiment(args.features, args.random_state)
    metrics = save_results(result, args.output_dir)
    print("Selected features:")
    for name in result["selected_features"]:
        print(f"  - {name}")
    print("\nHoldout performance:")
    print(json.dumps({
        "selected_features_model": metrics["selected_features_model"],
        "all_features_model": metrics["all_features_model"],
    }, indent=2))
    print(f"\nResults saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
