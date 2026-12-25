"""
Model validation utilities.

This module reproduces the exact BN-vs-Naive-Bayes validation workflow that
was developed and tested in the project notebook (cells "BAYESIAN NETWORK
VALIDATION" and "BAYESIAN NETWORK vs NAIVE BAYES"). No shortcuts or dummy
numbers are used - every metric below is computed live from a train/test
split of the same synthetic dataset the Bayesian Network is trained on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline

from model import STATES, BayesianNetworkSimulator

FEATURES = [
    "AcademicStress",
    "SleepQuality",
    "Anxiety",
    "PhysicalActivity",
    "SocialInteraction",
    "Workload",
]


def _weighted_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, labels=STATES, average="weighted", zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, labels=STATES, average="weighted", zero_division=0
        ),
        "F1-Score": f1_score(
            y_true, y_pred, labels=STATES, average="weighted", zero_division=0
        ),
    }


def run_validation(data: pd.DataFrame, test_size: float = 0.20, seed: int = 42):
    """Train/test split -> fit a fresh BN on the training fold -> evaluate
    both the Bayesian Network and a Categorical Naive Bayes classifier on the
    held-out test fold. Mirrors the notebook exactly (same split, same
    stratification, same weighted metrics).
    """
    train_data, test_data = train_test_split(
        data,
        test_size=test_size,
        random_state=seed,
        stratify=data["DepressionRisk"],
    )

    # ---- Bayesian Network -------------------------------------------------
    validation_bn = BayesianNetworkSimulator(train_data)

    y_true = test_data["DepressionRisk"].values
    bn_predictions = []
    for _, row in test_data.iterrows():
        row_evidence = {feature: row[feature] for feature in FEATURES}
        row_posterior = validation_bn.posterior_risk(row_evidence)
        bn_predictions.append(max(row_posterior, key=row_posterior.get))
    bn_predictions = np.array(bn_predictions)

    bn_metrics = _weighted_metrics(y_true, bn_predictions)
    bn_cm = confusion_matrix(y_true, bn_predictions, labels=STATES)

    # ---- Naive Bayes (baseline) -------------------------------------------
    nb_model = Pipeline(
        [
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
            ("classifier", CategoricalNB()),
        ]
    )
    X_train, y_train = train_data[FEATURES], train_data["DepressionRisk"]
    X_test, y_test = test_data[FEATURES], test_data["DepressionRisk"]

    nb_model.fit(X_train, y_train)
    nb_predictions = nb_model.predict(X_test)

    nb_metrics = _weighted_metrics(y_test, nb_predictions)
    nb_cm = confusion_matrix(y_test, nb_predictions, labels=STATES)

    # ---- Combined comparison table -----------------------------------------
    comparison = pd.DataFrame(
        {
            "Metric": list(bn_metrics.keys()),
            "Bayesian Network": [v * 100 for v in bn_metrics.values()],
            "Naive Bayes": [nb_metrics[k] * 100 for k in bn_metrics.keys()],
        }
    ).round(2)
    comparison["BN - NB Difference"] = (
        comparison["Bayesian Network"] - comparison["Naive Bayes"]
    ).round(2)

    return {
        "train_size": len(train_data),
        "test_size": len(test_data),
        "bn_metrics": bn_metrics,
        "nb_metrics": nb_metrics,
        "bn_confusion_matrix": bn_cm,
        "nb_confusion_matrix": nb_cm,
        "comparison_table": comparison,
        "labels": STATES,
    }
