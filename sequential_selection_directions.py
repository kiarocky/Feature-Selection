"""Compare forward and backward sequential feature selection on WDBC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feature_selection import load_dataset

DEFAULT_SEED = 42
DEFAULT_FEATURES = 5


def run_experiment(
    n_selected_features: int = DEFAULT_FEATURES,
    random_state: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit each selector on train data, then evaluate on one untouched holdout."""
    X, y = load_dataset()
    if not 1 <= n_selected_features < X.shape[1]:
        raise ValueError(f"n_selected_features must be between 1 and {X.shape[1] - 1}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )
    selector_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    selector_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    selected: dict[str, list[str]] = {}

    for direction in ("forward", "backward"):
        selector = SequentialFeatureSelector(
            selector_model,
            n_features_to_select=n_selected_features,
            direction=direction,
            scoring="accuracy",
            cv=selector_cv,
            n_jobs=1,
        )
        selector.fit(X_train, y_train)
        selected[direction] = list(X.columns[selector.get_support()])

    evaluation: dict[str, dict[str, float]] = {}
    for subset_name, columns in {
        "forward": selected["forward"],
        "backward": selected["backward"],
        "all_features": list(X.columns),
    }.items():
        model = RandomForestClassifier(
            n_estimators=500, max_depth=4, class_weight="balanced",
            random_state=random_state, n_jobs=1,
        )
        model.fit(X_train[columns], y_train)
        train_pred = model.predict(X_train[columns])
        test_pred = model.predict(X_test[columns])
        evaluation[subset_name] = {
            "n_features": len(columns),
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "train_balanced_accuracy": float(balanced_accuracy_score(y_train, train_pred)),
            "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        }

    overlap = len(set(selected["forward"]) & set(selected["backward"]))
    union = len(set(selected["forward"]) | set(selected["backward"]))
    return {
        "X": X,
        "selected_features": selected,
        "evaluation": evaluation,
        "n_selected_features": n_selected_features,
        "forward_backward_overlap": overlap,
        "forward_backward_jaccard": overlap / union,
        "random_state": random_state,
        "selection_cv_folds": selector_cv.get_n_splits(),
        "test_size": 0.25,
    }


def save_results(result: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn bundled copy)",
        "n_samples": int(result["X"].shape[0]),
        "n_features_total": int(result["X"].shape[1]),
        "n_selected_features_per_direction": result["n_selected_features"],
        "selected_features": result["selected_features"],
        "label_mapping": {"0": "benign (B)", "1": "malignant (M)"},
        "test_size": result["test_size"],
        "random_state": result["random_state"],
        "selection_cv_folds": result["selection_cv_folds"],
        "selector": "StandardScaler + 5-nearest-neighbor classifier; accuracy scoring",
        "final_model": "RandomForestClassifier(n_estimators=500, max_depth=4, class_weight='balanced')",
        "holdout_metrics": result["evaluation"],
        "forward_backward_overlap": result["forward_backward_overlap"],
        "forward_backward_jaccard": result["forward_backward_jaccard"],
        "method_note": "Selectors are fitted on training data only. The holdout set is reserved for final evaluation.",
        "interpretation_note": "This is one seeded holdout result, not a guarantee of future performance.",
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"direction": direction, "feature": name} for direction, names in result["selected_features"].items() for name in names]
    ).to_csv(output / "selected_features.csv", index=False)
    pd.DataFrame.from_dict(result["evaluation"], orient="index").rename_axis("feature_set").to_csv(
        output / "holdout_metrics.csv"
    )

    names = ["forward", "backward", "all_features"]
    labels = ["Forward (5)", "Backward (5)", "All 30"]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.8))
    a = ax.bar(x - width / 2, [result["evaluation"][k]["test_accuracy"] for k in names], width, label="Accuracy", color="#277da1")
    b = ax.bar(x + width / 2, [result["evaluation"][k]["test_balanced_accuracy"] for k in names], width, label="Balanced accuracy", color="#f9844a")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Holdout score")
    ax.set_title("Forward vs. backward feature selection")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    ax.bar_label(a, fmt="%.3f", padding=3)
    ax.bar_label(b, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(output / "direction_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=DEFAULT_FEATURES)
    parser.add_argument("--random-state", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results" / "sequential_selector")
    args = parser.parse_args()
    result = run_experiment(args.features, args.random_state)
    metrics = save_results(result, args.output_dir)
    print(json.dumps({
        "selected_features": metrics["selected_features"],
        "holdout_metrics": metrics["holdout_metrics"],
        "forward_backward_jaccard": metrics["forward_backward_jaccard"],
    }, indent=2))
    print(f"\nResults saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
