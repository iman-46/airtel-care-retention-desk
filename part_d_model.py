"""Part D Task 1: create the fixed split, lazy baseline and SMOTE counts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


FEATURES_PATH = Path("outputs/subscriber_features.csv")
REPORT_PATH = Path("outputs/split_and_baseline.json")
LEAKAGE_SCAN_PATH = Path("outputs/leakage_scan.csv")
LEAKAGE_COMPARISON_PATH = Path("outputs/leakage_model_comparison.csv")
MODEL_COMPARISON_PATH = Path("outputs/model_comparison.csv")
IMBALANCE_COMPARISON_PATH = Path("outputs/imbalance_comparison.csv")
THRESHOLD_TABLE_PATH = Path("outputs/threshold_table.csv")
CHOSEN_THRESHOLD_PATH = Path("outputs/chosen_threshold.json")
COEFFICIENTS_PATH = Path("outputs/lr_coefficients.csv")
CHURN_SCORES_PATH = Path("outputs/churn_scores.csv")
CHURN_SCORES_SUMMARY_PATH = Path("outputs/churn_scores_summary.json")

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]
TARGET = "churned"


def prepare_features(path=FEATURES_PATH):
    """Read features in file order, fill empty ticket counts, and dummy-encode."""
    frame = pd.read_csv(path)
    frame[["tickets_90d", "high_priority_tickets"]] = frame[
        ["tickets_90d", "high_priority_tickets"]
    ].fillna(0)

    candidates = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES
    x = pd.get_dummies(
        frame[candidates], columns=CATEGORICAL_CANDIDATES, drop_first=True
    ).astype(float)
    y = frame[TARGET].astype(int)
    return frame, x, y


def calculate_task1(path=FEATURES_PATH):
    """Compute the specified stratified split, lazy baseline and SMOTE counts."""
    frame, x, y = prepare_features(path)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    lazy_predictions = np.zeros(len(y_test), dtype=int)
    lazy_accuracy = float(np.mean(lazy_predictions == y_test.to_numpy()))
    positive_mask = y_test.to_numpy() == 1
    lazy_recall = float(
        np.sum(lazy_predictions[positive_mask] == 1) / np.sum(positive_mask)
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train_imputed = imputer.fit_transform(x_train)
    x_train_scaled = scaler.fit_transform(x_train_imputed)
    x_train_resampled, y_train_resampled = SMOTE(random_state=42).fit_resample(
        x_train_scaled, y_train
    )

    result = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": lazy_accuracy,
        "lazy_recall": lazy_recall,
        "smote_train_rows": int(x_train_resampled.shape[0]),
        "smote_train_churners": int(np.sum(y_train_resampled == 1)),
    }
    return result, x, frame


def calculate_leakage_scan(frame, y):
    """Calculate direction-free single-feature ROC-AUCs across all rows."""
    scan_features = frame[NUMERIC_CANDIDATES].copy()
    scan_features["avg_resolution_hours"] = pd.to_numeric(
        scan_features["avg_resolution_hours"], errors="coerce"
    )
    scan_features["avg_resolution_hours"] = scan_features[
        "avg_resolution_hours"
    ].fillna(scan_features["avg_resolution_hours"].median())
    scan_features["retention_offer_declined"] = pd.to_numeric(
        frame["retention_offer_declined"], errors="raise"
    )
    scan_features["cancellation_reason"] = (
        frame["cancellation_reason"].fillna("").astype(str).str.strip().ne("")
    ).astype(int)

    results = []
    for feature in scan_features.columns:
        auc = float(roc_auc_score(y, scan_features[feature]))
        direction_free_auc = max(auc, 1.0 - auc)
        results.append({
            "feature": feature,
            "single_feature_auc": direction_free_auc,
            "flagged": direction_free_auc >= 0.90,
        })
    return results


def _split_design(x, y):
    return train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )


def calculate_leakage_model_comparison(frame, clean_features, y):
    """Fit clean and leakage-augmented logistic pipelines on identical splits."""
    leak_features = pd.DataFrame(index=frame.index)
    leak_features["retention_offer_declined"] = pd.to_numeric(
        frame["retention_offer_declined"], errors="raise"
    )
    leak_features["cancellation_reason"] = (
        frame["cancellation_reason"].fillna("").astype(str).str.strip().ne("")
    ).astype(int)
    with_leaks = pd.concat([clean_features, leak_features], axis=1)

    result_rows = []
    split_indices = None
    for variant, features in (("clean", clean_features), ("with_leaks", with_leaks)):
        x_train, x_test, y_train, y_test = _split_design(features, y)
        indices = (x_train.index.tolist(), x_test.index.tolist())
        if split_indices is None:
            split_indices = indices
        elif indices != split_indices:
            raise RuntimeError("Leakage comparison did not reuse Task 1 split indices")

        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(random_state=42, max_iter=1000),
        )
        pipeline.fit(x_train, y_train)
        test_probabilities = pipeline.predict_proba(x_test)[:, 1]
        test_auc = roc_auc_score(y_test, test_probabilities)

        coefficients = np.abs(
            pipeline.named_steps["logisticregression"].coef_.ravel()
        )
        largest_index = int(np.argmax(coefficients))
        largest_abs_coefficient = float(coefficients[largest_index])
        other_coefficients = np.delete(coefficients, largest_index)
        median_abs_other_coefficients = float(np.median(other_coefficients))
        result_rows.append({
            "variant": variant,
            "test_auc": float(test_auc),
            "largest_abs_coefficient": largest_abs_coefficient,
            "median_abs_other_coefficients": median_abs_other_coefficients,
        })
    return result_rows


def calculate_task2(path=FEATURES_PATH):
    """Compute Part D Task 2 leakage diagnostics without rewriting Task 1 output."""
    frame, clean_features, y = prepare_features(path)
    scan_rows = calculate_leakage_scan(frame, y)
    model_rows = calculate_leakage_model_comparison(frame, clean_features, y)
    return scan_rows, model_rows


def _task3_models():
    """Return the sixteen Part D Task 3 estimators in the required order."""
    return [
        ("lr", LogisticRegression(random_state=42, max_iter=1000)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=42
        )),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42
        )),
        ("gb_lr0.5", GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42
        )),
    ]


def calculate_task3(path=FEATURES_PATH):
    """Cross-validate the required model families on the fixed training split."""
    _, clean_features, y = prepare_features(path)
    x_train, _, y_train, _ = _split_design(clean_features, y)
    cross_validation = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    scoring = {
        "f1": "f1",
        "auc": "roc_auc",
        "accuracy": "accuracy",
    }

    rows = []
    for name, estimator in _task3_models():
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            estimator,
        )
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cross_validation,
            scoring=scoring,
            return_train_score=True,
        )
        cv_f1_mean = float(np.mean(scores["test_f1"]))
        cv_f1_std = float(np.std(scores["test_f1"], ddof=1))
        cv_auc_mean = float(np.mean(scores["test_auc"]))
        cv_auc_std = float(np.std(scores["test_auc"], ddof=1))
        rows.append({
            "model": name,
            "cv_f1_mean": cv_f1_mean,
            "cv_f1_std": cv_f1_std,
            "cv_auc_mean": cv_auc_mean,
            "cv_auc_std": cv_auc_std,
            "cv_auc_low": cv_auc_mean - 2 * cv_auc_std,
            "cv_auc_high": cv_auc_mean + 2 * cv_auc_std,
            "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
            "train_accuracy_mean": float(np.mean(scores["train_accuracy"])),
            "fit_seconds_mean": float(np.mean(scores["fit_time"])),
        })
    return rows


def calculate_task4(path=FEATURES_PATH):
    """Compare logistic-regression imbalance strategies on the fixed test set."""
    _, clean_features, y = prepare_features(path)
    x_train, x_test, y_train, y_test = _split_design(clean_features, y)
    if len(x_test) != 478:
        raise RuntimeError(f"Expected the unchanged 478-row test set, got {len(x_test)}")

    rows = []
    for strategy, class_weight in [
        ("none", None),
        ("class_weight_balanced", "balanced"),
    ]:
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                random_state=42,
                max_iter=1000,
                class_weight=class_weight,
            ),
        )
        pipeline.fit(x_train, y_train)
        probabilities = pipeline.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        rows.append({
            "strategy": strategy,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
        })

    preprocessing = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    x_train_scaled = preprocessing.fit_transform(x_train)
    x_test_scaled = preprocessing.transform(x_test)
    x_train_smote, y_train_smote = SMOTE(random_state=42).fit_resample(
        x_train_scaled, y_train
    )
    smote_model = LogisticRegression(random_state=42, max_iter=1000)
    smote_model.fit(x_train_smote, y_train_smote)
    smote_probabilities = smote_model.predict_proba(x_test_scaled)[:, 1]
    smote_predictions = (smote_probabilities >= 0.5).astype(int)
    rows.append({
        "strategy": "smote",
        "accuracy": float(accuracy_score(y_test, smote_predictions)),
        "precision": float(precision_score(y_test, smote_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, smote_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, smote_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, smote_probabilities)),
    })
    details = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "smote_train_rows": int(len(x_train_smote)),
        "smote_train_churners": int(np.sum(y_train_smote == 1)),
    }
    return rows, details


def calculate_task5(path=FEATURES_PATH):
    """Select outreach thresholds by net value and F1 on the fixed test split."""
    _, clean_features, y = prepare_features(path)
    x_train, x_test, y_train, y_test = _split_design(clean_features, y)
    if len(x_test) != 478:
        raise RuntimeError(f"Expected the unchanged 478-row test set, got {len(x_test)}")

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    truth = y_test.to_numpy(dtype=int)

    thresholds = (np.arange(10, 71, 5) / 100).tolist()
    rows = []
    doubled_cost_rows = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        tp = int(np.sum((predictions == 1) & (truth == 1)))
        fp = int(np.sum((predictions == 1) & (truth == 0)))
        fn = int(np.sum((predictions == 0) & (truth == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        net_value = int(round(tp * 0.35 * 4800 - (tp + fp) * 500))
        double_cost_value = int(round(tp * 0.35 * 4800 - (tp + fp) * 1000))
        rows.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "net_value_inr": net_value,
        })
        doubled_cost_rows.append({
            "threshold": float(threshold),
            "net_value_inr": double_cost_value,
        })

    net_value_max_row = max(rows, key=lambda row: row["net_value_inr"])
    best_f1 = max(row["f1"] for row in rows)
    f1_max_row = min(
        (row for row in rows if np.isclose(row["f1"], best_f1, rtol=0, atol=1e-12)),
        key=lambda row: row["threshold"],
    )
    chosen = {
        "threshold": net_value_max_row["threshold"],
        "net_value_inr": net_value_max_row["net_value_inr"],
        "f1_optimal_threshold": f1_max_row["threshold"],
        "net_value_at_f1_optimal_inr": f1_max_row["net_value_inr"],
    }
    doubled_cost_best = max(
        doubled_cost_rows, key=lambda row: row["net_value_inr"]
    )
    return rows, chosen, doubled_cost_rows, doubled_cost_best


def calculate_task6(path=FEATURES_PATH, chosen_threshold_path=CHOSEN_THRESHOLD_PATH):
    """Fit training coefficients and score all subscribers out of fold."""
    frame, x, y = prepare_features(path)
    x_train, _, y_train, _ = _split_design(x, y)

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    pipeline.fit(x_train, y_train)
    model = pipeline.named_steps["logisticregression"]
    coefficient_rows = [
        {"feature": feature, "coefficient": float(coefficient)}
        for feature, coefficient in zip(x.columns, model.coef_[0])
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probabilities = cross_val_predict(
        pipeline,
        x,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    threshold = float(json.loads(
        Path(chosen_threshold_path).read_text(encoding="utf-8")
    )["threshold"])
    bands = np.where(
        oof_probabilities >= threshold,
        "High",
        np.where(oof_probabilities >= threshold / 2, "Medium", "Low"),
    )
    scores = pd.DataFrame({
        "subscriber_id": frame["subscriber_id"],
        "churn_probability": np.round(oof_probabilities, 4),
        "risk_band": bands,
    })

    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ("High", "Medium", "Low"):
        mask = bands == band
        rows_per_band[band] = int(mask.sum())
        churn_rate_per_band[band] = (
            float(y.to_numpy()[mask].mean()) if mask.any() else 0.0
        )
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, oof_probabilities)),
        "threshold": threshold,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    return coefficient_rows, scores, summary


def main():
    task1, _, _ = calculate_task1()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(task1, indent=2) + "\n", encoding="utf-8")

    leakage_scan, leakage_models = calculate_task2()
    pd.DataFrame(
        leakage_scan,
        columns=["feature", "single_feature_auc", "flagged"],
    ).to_csv(LEAKAGE_SCAN_PATH, index=False)
    pd.DataFrame(
        leakage_models,
        columns=[
            "variant", "test_auc", "largest_abs_coefficient",
            "median_abs_other_coefficients",
        ],
    ).to_csv(LEAKAGE_COMPARISON_PATH, index=False)

    model_rows = calculate_task3()
    pd.DataFrame(
        model_rows,
        columns=[
            "model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
            "cv_auc_low", "cv_auc_high", "cv_accuracy_mean",
            "train_accuracy_mean", "fit_seconds_mean",
        ],
    ).to_csv(MODEL_COMPARISON_PATH, index=False)

    imbalance_rows, _ = calculate_task4()
    pd.DataFrame(
        imbalance_rows,
        columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"],
    ).to_csv(IMBALANCE_COMPARISON_PATH, index=False)

    threshold_rows, chosen, _, _ = calculate_task5()
    pd.DataFrame(
        threshold_rows,
        columns=[
            "threshold", "tp", "fp", "fn", "precision", "recall", "f1",
            "net_value_inr",
        ],
    ).to_csv(THRESHOLD_TABLE_PATH, index=False)
    CHOSEN_THRESHOLD_PATH.write_text(
        json.dumps(chosen, indent=2) + "\n", encoding="utf-8"
    )

    coefficient_rows, scores, summary = calculate_task6()
    COEFFICIENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coefficient_rows, columns=["feature", "coefficient"]).to_csv(
        COEFFICIENTS_PATH, index=False
    )
    scores.to_csv(CHURN_SCORES_PATH, index=False)
    CHURN_SCORES_SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("Part D outputs written: Tasks 1-6")
    print("Task 1 baseline:", task1)
    print("Task 5 selected threshold:", chosen)
    print("Task 6 churn score summary:", summary)


if __name__ == "__main__":
    main()
