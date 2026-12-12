"""
utils.py -- Shared modelling utilities
NC4 Lab VR Maze Analysis -- Pipeline V2

Provides:
    run_lopo()      -- Leave-One-Participant-Out cross-validation loop
    save_results()  -- Save metrics + predictions to results/<track>/<model>/results.json
"""

import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ---------------------------------------------------------------------------
# LOPO-CV
# ---------------------------------------------------------------------------

def run_lopo(model_fn, X, y, participant_ids, scale=True):
    """
    Leave-One-Participant-Out cross-validation.

    Parameters
    ----------
    model_fn : callable
        Returns a fresh (unfitted) sklearn-compatible model each call.
    X : np.ndarray, shape (n_participants, n_features)
        Feature matrix, one row per participant.
    y : np.ndarray, shape (n_participants,)
        Binary labels (0 = young, 1 = old).
    participant_ids : list or np.ndarray
        Participant ID for each row -- used to name per-fold results.
    scale : bool
        If True, fit StandardScaler on train fold and apply to test fold.
        Set False for tree-based models if desired, but True by default.

    Returns
    -------
    dict with keys:
        predictions     list of int, predicted label per participant
        probabilities   list of float, P(old) per participant (if available)
        labels          list of int, true labels
        participant_ids list, participant ids in order
        per_fold        list of dicts, one per fold with participant_id + pred + true
    """
    n = len(y)
    predictions = np.zeros(n, dtype=int)
    # probability of positive class; falls back to prediction if model has no predict_proba
    probabilities = np.zeros(n, dtype=float)

    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False

        X_train, X_test = X[train_mask], X[i : i + 1]
        y_train = y[train_mask]

        if scale:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        X_train = np.nan_to_num(X_train)
        X_test = np.nan_to_num(X_test)

        model = model_fn()
        model.fit(X_train, y_train)

        predictions[i] = int(model.predict(X_test)[0])

        if hasattr(model, "predict_proba"):
            probabilities[i] = float(model.predict_proba(X_test)[0][1])
        else:
            probabilities[i] = float(predictions[i])

    per_fold = [
        {
            "participant_id": str(participant_ids[i]),
            "true_label": int(y[i]),
            "predicted_label": int(predictions[i]),
            "prob_old": float(probabilities[i]),
        }
        for i in range(n)
    ]

    return {
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist(),
        "labels": y.tolist(),
        "participant_ids": [str(p) for p in participant_ids],
        "per_fold": per_fold,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(labels, predictions, probabilities):
    """
    Compute balanced accuracy, AUC, F1, confusion matrix.

    Parameters
    ----------
    labels        : list/array of int, true labels
    predictions   : list/array of int, predicted labels
    probabilities : list/array of float, P(old) for each sample

    Returns
    -------
    dict of scalar metrics
    """
    y_true = np.array(labels)
    y_pred = np.array(predictions)
    y_prob = np.array(probabilities)

    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(np.mean(y_true == y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()

    # AUC requires at least one sample per class
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = None

    tn, fp, fn, tp = np.array(cm).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else None  # recall for old
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None  # recall for young

    return {
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "auc": auc,
        "f1": f1,
        "f1_macro": f1_macro,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "confusion_matrix": cm,
        "n_participants": int(len(y_true)),
        "n_young": int(np.sum(y_true == 0)),
        "n_old": int(np.sum(y_true == 1)),
    }


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_results(track, model_name, lopo_output, metrics, model_params=None):
    """
    Save results to results/<track>/<model_name>/results.json.

    Parameters
    ----------
    track        : str, e.g. "handcrafted_features" or "raw_timeseries"
    model_name   : str, e.g. "RF" or "LSTM"
    lopo_output  : dict returned by run_lopo()
    metrics      : dict returned by compute_metrics()
    model_params : dict or None, hyperparameters used
    """
    # resolve path relative to the repository root, i.e. <root>/results/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "..", "..", "results", track, model_name)
    os.makedirs(results_dir, exist_ok=True)

    output = {
        "track": track,
        "model": model_name,
        "model_params": model_params or {},
        "metrics": metrics,
        "per_fold": lopo_output["per_fold"],
    }

    out_path = os.path.join(results_dir, "results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"[{model_name}] Results saved to {out_path}")
    _print_summary(model_name, metrics)


def _print_summary(model_name, metrics):
    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  Balanced Accuracy : {metrics['balanced_accuracy']:.3f}")
    print(f"  Accuracy          : {metrics['accuracy']:.3f}")
    if metrics.get("auc") is not None:
        print(f"  AUC               : {metrics['auc']:.3f}")
    print(f"  F1 (macro)        : {metrics['f1_macro']:.3f}")
    if metrics.get("sensitivity") is not None:
        print(f"  Sensitivity       : {metrics['sensitivity']:.3f}")
    if metrics.get("specificity") is not None:
        print(f"  Specificity       : {metrics['specificity']:.3f}")
    cm = metrics["confusion_matrix"]
    print(f"  Confusion Matrix  : TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")
    print(f"{'='*50}\n")
