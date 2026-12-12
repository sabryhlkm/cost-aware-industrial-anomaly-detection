"""Exact score sweeps and prevalence-adjusted quality economics."""
import numpy as np
import pandas as pd


def expected_cost(fpr, fnr, cost):
    p = cost["p"]
    if not 0 <= p <= 1:
        raise ValueError("Production prevalence must be between zero and one")
    return ((1 - p) * (fpr * cost["fp"] + (1 - fpr) * cost["tn"])
            + p * (fnr * cost["fn"] + (1 - fnr) * cost["tp"]))


def evaluate(labels, rejected, cost):
    y = np.asarray(labels, dtype=bool)
    predicted = np.asarray(rejected, dtype=bool)
    tn = int(np.sum(~y & ~predicted))
    fp = int(np.sum(~y & predicted))
    tp = int(np.sum(y & predicted))
    fn = int(np.sum(y & ~predicted))
    if not (tn + fp and tp + fn):
        raise ValueError("Both classes must be represented")
    fpr = fp / (fp + tn)
    fnr = fn / (fn + tp)
    unit = expected_cost(fpr, fnr, cost)
    volume = cost["volume"]
    expected_fp = volume*(1-cost["p"])*fpr
    expected_fn = volume*cost["p"]*fnr
    expected_tp = volume*cost["p"]*(1-fnr)
    return dict(expected_fp=expected_fp, expected_fn=expected_fn, expected_tp=expected_tp,
                projected_precision=expected_tp/(expected_tp+expected_fp) if expected_tp+expected_fp else np.nan,
                tn=tn, fp=fp, tp=tp, fn=fn, fpr=fpr, fnr=fnr, recall=1-fnr,
                specificity=1-fpr, accuracy=(tp+tn)/len(y), balanced_accuracy=1-(fpr+fnr)/2,
                precision=tp/(tp+fp) if tp+fp else np.nan, f1=2*tp/(2*tp+fp+fn),
                observed_cost=tn*cost["tn"]+fp*cost["fp"]+tp*cost["tp"]+fn*cost["fn"],
                expected_cost=unit, production_cost=cost["volume"]*unit)


def sweep(labels, scores, cost):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Anomaly scores must be finite")
    thresholds = np.r_[-np.inf, np.unique(scores), np.inf]
    return pd.DataFrame([
        dict(threshold=t, threshold_kind=("reject_all" if np.isneginf(t) else
                                         "accept_all" if np.isposinf(t) else "finite"),
             **evaluate(labels, scores >= t, cost))
        for t in thresholds
    ])


def choose(curve, policy):
    if policy == "economic":
        order, ascending = ["expected_cost", "fpr", "fnr", "threshold"], [True, True, True, False]
    elif policy == "f1":
        order, ascending = ["f1", "fpr", "fnr", "threshold"], [False, True, True, False]
    elif policy == "youden":
        order, ascending = ["balanced_accuracy", "fpr", "fnr", "threshold"], [False, True, True, False]
    else:
        raise ValueError(f"Unknown threshold policy {policy}")
    return curve.sort_values(order, ascending=ascending).iloc[0]
