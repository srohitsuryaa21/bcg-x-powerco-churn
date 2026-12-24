"""Score the synthetic test accounts with the project's own model for the browser demo.

Run from the repository root: python demo/export.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from run import policy, rank_flags
from simulate import features, simulate

x, y = features(*simulate(12000))
train, test, labels, actual = train_test_split(x, y, test_size=0.25, stratify=y, random_state=42)
model = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=2).fit(train, labels)
scores = model.predict_proba(test)[:, 1]
saved = json.loads((HERE.parent / "results" / "synthetic.json").read_text())
for p in (1, 5, 10, 20, 50):
    now = policy(actual, rank_flags(scores, p / 100))
    print(p, now["caught"], "saved", saved["budgets"][str(p)]["caught"])
order = np.argsort(-scores, kind="stable")
rows = test.iloc[order]
data = {
    "auc": saved["test_roc_auc"], "departures": int(actual.sum()), "folds": saved["training_average_precision"],
    "columns": ["account", "score", "left", "tenure_months", "months_to_renewal", "annual_kwh", "complaints",
                "dual_fuel", "price_change"],
    "rows": [[int(i), round(float(s), 4), int(c), int(r.tenure_months), int(r.months_to_renewal), int(r.annual_kwh),
              int(r.complaints), int(r.dual_fuel), round(float(r.price_change), 4)]
             for i, s, c, r in zip(rows.index, scores[order], actual.iloc[order], rows.itertuples())],
}
(HERE / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
