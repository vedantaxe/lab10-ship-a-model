"""Model construction, training and classification evaluation."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.config import Config
from stationwatch.data import DataSplit

SELECTION_METRIC = "average_precision"


def build_model(config: Config):
    """Construct an unfitted model using validated settings."""
    if config.model_type == "logistic":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=config.logistic_c,
                        max_iter=2000,
                        random_state=config.seed,
                    ),
                ),
            ]
        )

    if config.model_type == "forest":
        return RandomForestClassifier(
            n_estimators=config.forest_n_estimators,
            max_depth=config.forest_max_depth,
            random_state=config.seed,
            n_jobs=1,
        )

    raise ValueError(f"Unsupported model type: {config.model_type}")


def evaluate_probabilities(y_true, probabilities, threshold=0.5):
    """Calculate probability-based and threshold-based metrics."""
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(model, X, y, threshold=0.5):
    """Evaluate a fitted classifier on explicitly supplied records."""
    probabilities = model.predict_proba(X)[:, 1]

    return evaluate_probabilities(
        y,
        probabilities,
        threshold=threshold,
    )


def train_model(config: Config, data: DataSplit):
    """Fit on training rows and evaluate only on validation rows."""
    model = build_model(config)

    model.fit(
        data.X_train,
        data.y_train,
    )

    metrics = evaluate_model(
        model,
        data.X_validation,
        data.y_validation,
        threshold=config.warning_threshold,
    )

    return model, metrics


def train_baseline(config: Config, data: DataSplit):
    """Fit and evaluate the most-common-label baseline."""
    model = DummyClassifier(
        strategy="most_frequent",
        random_state=config.seed,
    )

    model.fit(
        data.X_train,
        data.y_train,
    )

    metrics = evaluate_model(
        model,
        data.X_validation,
        data.y_validation,
        threshold=config.warning_threshold,
    )

    return model, metrics
