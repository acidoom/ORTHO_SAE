"""Classifiers trained on SAE feature activations."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder

from ortho_sae.analysis.metrics import compute_classification_metrics
from ortho_sae.utils.logging import get_logger

log = get_logger("analysis.classifier")


class SAEFeatureClassifier:
    """Train and evaluate classifiers on SAE feature activations."""

    def __init__(self) -> None:
        self.label_encoder = LabelEncoder()
        self.clf = None

    def train_and_evaluate(
        self,
        train_features: np.ndarray,
        train_labels: list[str],
        test_features: np.ndarray,
        test_labels: list[str],
        feature_subset: list[int] | None = None,
    ) -> dict:
        """Train logistic regression on SAE features and evaluate.

        Args:
            train_features: [n_train, d_sae] mean SAE activations.
            train_labels: Category labels for training set.
            test_features: [n_test, d_sae] mean SAE activations.
            test_labels: Category labels for test set.
            feature_subset: Optional list of feature indices to use.

        Returns:
            Dict of metrics.
        """
        if feature_subset is not None:
            train_features = train_features[:, feature_subset]
            test_features = test_features[:, feature_subset]

        # Encode labels
        all_labels = list(set(train_labels + test_labels))
        self.label_encoder.fit(all_labels)
        y_train = self.label_encoder.transform(train_labels)
        y_test = self.label_encoder.transform(test_labels)
        label_names = list(self.label_encoder.classes_)

        # Train
        self.clf = LogisticRegression(
            max_iter=1000,
            multi_class="multinomial",
            solver="lbfgs",
            class_weight="balanced",
        )
        self.clf.fit(train_features, y_train)

        # Evaluate
        y_pred = self.clf.predict(test_features)
        y_proba = self.clf.predict_proba(test_features)

        metrics = compute_classification_metrics(
            y_test, y_pred, y_proba, label_names=label_names
        )

        # Feature importance (logistic regression coefficients)
        metrics["feature_importance"] = {
            label: self.clf.coef_[i].tolist()
            for i, label in enumerate(label_names)
        }

        log.info(
            "Classification: accuracy=%.3f, macro_f1=%.3f, auc=%.3f",
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics.get("auc_roc_ovr", 0),
        )

        return metrics


# ---------------------------------------------------------------------------
# Binary vishing detection
# ---------------------------------------------------------------------------

def _to_binary_labels(
    labels: list[str],
    positive_label: str = "urgent_manipulative",
) -> np.ndarray:
    """Convert multi-class labels to binary: positive_label → 1, everything else → 0."""
    return np.array([1 if l == positive_label else 0 for l in labels])


class BinaryVishingClassifier:
    """Binary classifier: vishing (urgent_manipulative) vs. everything else.

    Supports training on all SAE features or a sparse subset (top-K
    most discriminative features) for interpretable urgency gating.
    """

    def __init__(self, positive_label: str = "urgent_manipulative") -> None:
        self.positive_label = positive_label
        self.clf = None

    def train_and_evaluate(
        self,
        train_features: np.ndarray,
        train_labels: list[str],
        test_features: np.ndarray,
        test_labels: list[str],
        feature_subset: list[int] | None = None,
    ) -> dict:
        """Train binary logistic regression for vishing detection.

        Args:
            train_features: [n_train, d_sae] mean SAE activations.
            train_labels: Category labels for training set.
            test_features: [n_test, d_sae] mean SAE activations.
            test_labels: Category labels for test set.
            feature_subset: Optional list of feature indices to use.

        Returns:
            Dict with binary classification metrics.
        """
        if feature_subset is not None:
            train_features = train_features[:, feature_subset]
            test_features = test_features[:, feature_subset]

        y_train = _to_binary_labels(train_labels, self.positive_label)
        y_test = _to_binary_labels(test_labels, self.positive_label)

        self.clf = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
        )
        self.clf.fit(train_features, y_train)

        y_pred = self.clf.predict(test_features)
        y_proba = self.clf.predict_proba(test_features)[:, 1]  # P(vishing)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        try:
            metrics["auc_roc"] = roc_auc_score(y_test, y_proba)
        except ValueError:
            metrics["auc_roc"] = None

        # Coefficients for interpretability
        metrics["coef"] = self.clf.coef_[0].tolist()
        metrics["intercept"] = self.clf.intercept_[0].item()
        metrics["n_features_used"] = train_features.shape[1]
        metrics["positive_label"] = self.positive_label
        metrics["train_positive_rate"] = float(y_train.mean())
        metrics["test_positive_rate"] = float(y_test.mean())

        log.info(
            "Binary vishing: acc=%.3f, prec=%.3f, rec=%.3f, f1=%.3f, auc=%.3f",
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics.get("auc_roc", 0) or 0,
        )

        return metrics

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return P(vishing) for each sample."""
        return self.clf.predict_proba(features)[:, 1]


def sparse_feature_gate_sweep(
    train_features: np.ndarray,
    train_labels: list[str],
    test_features: np.ndarray,
    test_labels: list[str],
    discriminative_indices: list[int],
    k_values: list[int] | None = None,
    positive_label: str = "urgent_manipulative",
) -> dict:
    """Evaluate binary vishing detection using only top-K discriminative features.

    This tests how few SAE features are needed for effective vishing detection,
    simulating a lightweight "urgency gate" that fires on a sparse set of features.

    Args:
        train_features: [n_train, d_sae] full SAE activations.
        train_labels: Category labels for training set.
        test_features: [n_test, d_sae] full SAE activations.
        test_labels: Category labels for test set.
        discriminative_indices: Feature indices ranked by discrimination score
            (most discriminative first).
        k_values: List of K values to test. Defaults to [5, 10, 20, 50, 100].
        positive_label: Label treated as positive class.

    Returns:
        Dict mapping K → binary classification metrics.
    """
    if k_values is None:
        k_values = [5, 10, 20, 50, 100]

    results = {}
    for k in k_values:
        top_k_indices = discriminative_indices[:k]
        clf = BinaryVishingClassifier(positive_label=positive_label)
        metrics = clf.train_and_evaluate(
            train_features,
            train_labels,
            test_features,
            test_labels,
            feature_subset=top_k_indices,
        )
        metrics["k"] = k
        metrics["feature_indices"] = top_k_indices
        results[k] = metrics
        log.info("  K=%d → F1=%.3f, AUC=%.3f", k, metrics["f1"], metrics.get("auc_roc", 0) or 0)

    # Find best K by F1
    best_k = max(results, key=lambda k: results[k]["f1"])
    results["best_k"] = best_k
    results["best_metrics"] = results[best_k]

    log.info(
        "Sparse gate sweep: best K=%d (F1=%.3f, AUC=%.3f)",
        best_k,
        results[best_k]["f1"],
        results[best_k].get("auc_roc", 0) or 0,
    )

    return results


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def pca_baseline(
    train_features: np.ndarray,
    train_labels: list[str],
    test_features: np.ndarray,
    test_labels: list[str],
    n_components: int = 50,
) -> dict:
    """Baseline: PCA-reduced raw activations → logistic regression."""
    pca = PCA(n_components=n_components)
    train_pca = pca.fit_transform(train_features)
    test_pca = pca.transform(test_features)

    clf = SAEFeatureClassifier()
    metrics = clf.train_and_evaluate(train_pca, train_labels, test_pca, test_labels)
    metrics["pca_explained_variance_ratio"] = pca.explained_variance_ratio_.tolist()
    return metrics
