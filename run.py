"""Compare tariff features, then evaluate a fixed contact budget on unseen accounts."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from simulate import features, simulate


def policy(y, flags):
    tn, fp, fn, tp = map(int, confusion_matrix(y, flags, labels=[0, 1]).ravel())
    n = tn + fp + fn + tp
    if tp + fn == 0:
        raise ValueError("Need at least one departure for recall and lift")
    return {
        "contacts": tp + fp, "caught": tp, "false_alarms": fp, "missed": fn,
        "correct_stays": tn, "accuracy": (tn + tp) / n,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "lift": (tp / (tp + fp)) / ((tp + fn) / n) if tp + fp else None,
    }


def rank_flags(scores, share):
    if not 0 <= share <= 1:
        raise ValueError("Budget must be between zero and one")
    # Break score ties in the seeded test split order, never using labels.
    order = np.argsort(-np.asarray(scores), kind="stable")
    flags = np.zeros(len(scores), dtype=bool)
    flags[order[:round(share * len(scores))]] = True
    return flags


def analyse(n=12000, trees=200):
    x, y = features(*simulate(n))
    train, test, labels, actual = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=42
    )
    model = RandomForestClassifier(n_estimators=trees, min_samples_leaf=10,
                                   random_state=42, n_jobs=2)
    # Use identical training folds to isolate the contribution of price features.
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, labels))
    no_price = train.loc[:, ~train.columns.str.startswith("price_")]
    cv = {}
    for label, frame in [("without_prices", no_price), ("with_prices", train)]:
        ap = cross_val_score(model, frame, labels, cv=folds, scoring="average_precision")
        cv[label] = {"folds": ap.tolist(), "mean": float(ap.mean())}

    # Evaluate the pre-specified full forest once. Budgets are illustrative.
    model.fit(train, labels)
    scores = model.predict_proba(test)[:, 1]
    return {
        "source": "Synthetic only. See simulate.py for all assumptions.",
        "accounts": n, "trees": trees, "train": len(train), "test": len(test),
        "departures": int(actual.sum()), "training_average_precision": cv,
        "test_average_precision": float(average_precision_score(actual, scores)),
        "test_roc_auc": float(roc_auc_score(actual, scores)),
        "always_stay": policy(actual, np.zeros(len(actual))),
        "default": policy(actual, model.predict(test)),
        "budgets": {str(p): policy(actual, rank_flags(scores, p / 100))
                    for p in range(1, 101)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Smaller smoke test")
    args = parser.parse_args()
    result = analyse(1200, 30) if args.quick else analyse()
    path = Path("out") / ("quick.json" if args.quick else "metrics.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["source"])
    print(f"Test rows: {result['test']:,}   ROC AUC: {result['test_roc_auc']:.3f}")
    for p in [5, 10, 20]:
        row = result["budgets"][str(p)]
        print(f"{p:2d}% budget: {row['caught']} departures in {row['contacts']} calls")
    print(f"Aggregate results saved to {path}")
