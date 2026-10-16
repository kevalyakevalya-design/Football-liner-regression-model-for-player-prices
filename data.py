"""Train and test the ridge valuation model on the Premier League workbook.

Usage:
    python run_valuation.py Premier_League_Players.xlsx [--out valuation_output]

Steps:
1. Back-test: train on valuations before --test-from, score on later ones,
   and compare against simple median baselines.
2. Fit the final model on every valuation and save it as model.json.
3. Value every current player at --as-of and write predictions.xlsx.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from valuation.data import load_current_rows, load_valuation_rows
from valuation.liner_regression import ValuationBaseline, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workbook")
    parser.add_argument("--out", default="valuation_output")
    parser.add_argument("--test-from", default="2025-01-01", help="first valuation date in the test set")
    parser.add_argument("--as-of", default="2026-10-15", help="date to value current players at")
    parser.add_argument("--alpha", type=float, default=10.0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, _ = load_valuation_rows(args.workbook)
    train = [r for r in rows if r["valuation_date"] < args.test_from]
    test = [r for r in rows if r["valuation_date"] >= args.test_from]
    print(f"{len(rows)} valuations: {len(train)} train (before {args.test_from}), {len(test)} test")

    backtest = ValuationBaseline(args.alpha).fit(train)
    report = evaluate(backtest, train, test)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n{'model':<16}{'MAE (EUR)':>14}{'median AE':>14}{'RMSLE':>8}")
    for key in ("ridge", "global_median", "position_median"):
        m = report[key]
        print(f"{key:<16}{m['mae_eur']:>14,.0f}{m['median_absolute_error_eur']:>14,.0f}{m['rmsle']:>8.3f}")

    final = ValuationBaseline(args.alpha).fit(rows)
    final.save(out / "model.json")

    current, info = load_current_rows(args.workbook, args.as_of)
    table = []
    for report_row in final.explain(current):
        pid = report_row["player_id"]
        top = [f"{f['feature']} {f['direction']}" for f in report_row["factors"][:3]]
        table.append({
            "player_id": pid,
            **info[pid],
            "predicted_value_eur": round(report_row["estimated_market_value_eur"]),
            "top_factors": "; ".join(top),
            "warnings": "; ".join(report_row["warnings"]),
        })
    pd.DataFrame(table).sort_values("predicted_value_eur", ascending=False).to_excel(
        out / "predictions.xlsx", index=False)
    print(f"\nWrote {out / 'evaluation.json'}, {out / 'model.json'} and {out / 'predictions.xlsx'}"
          f" ({len(table)} players valued at {args.as_of})")


if __name__ == "__main__":
    main()
