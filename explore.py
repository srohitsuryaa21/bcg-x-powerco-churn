"""Inspect a contact budget without installing any machine learning packages."""
import argparse
import json
from pathlib import Path

SAMPLE = Path(__file__).parent / "results" / "synthetic.json"


def describe(report, budget):
    row = report["budgets"][str(budget)]
    expected = row["contacts"] * report["departures"] / report["test"]
    return (
        f"Synthetic holdout | {report['test']:,} accounts | {report['departures']} departures\n"
        f"Contact budget    {budget}% ({row['contacts']:,} accounts)\n"
        f"Departures on list    {row['caught']:>5}   (random expectation: {expected:.1f})\n"
        f"Stayers on list       {row['false_alarms']:>5}\n"
        f"Missed departures     {row['missed']:>5}\n"
        f"Precision {row['precision']:.1%}   Recall {row['recall']:.1%}   Lift {row['lift']:.2f}x\n"
        "These counts measure targeting, not the effect of an offer."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("percent", type=int, nargs="?", default=10)
    parser.add_argument("--report", type=Path, default=SAMPLE)
    args = parser.parse_args()
    if not 1 <= args.percent <= 100:
        parser.error("Enter a whole percentage from 1 to 100")
    print(describe(json.loads(args.report.read_text(encoding="utf-8")), args.percent))
