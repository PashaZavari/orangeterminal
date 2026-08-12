from __future__ import annotations

import argparse
import json
import sys

from .config import EngineConfig
from .data import fetch_yahoo_prices, load_csv_prices
from .engine import score_prices
from .reporting import compact_engine_summary, write_report_bundle


def build_parser():
    parser = argparse.ArgumentParser(
        prog="orange-score",
        description="Compute the Orange Score and current-conditioned RDE regime engine.",
    )
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--ticker", default="AAPL", help="Yahoo Finance ticker (default: AAPL)")
    source.add_argument("--csv", help="CSV containing date and price columns")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--date-column", default="date")
    parser.add_argument("--price-column", default="price")
    parser.add_argument("--fast", action="store_true", help="Use a reduced calibration grid")
    parser.add_argument("--allow-reversal", action="store_true", help="Allow terminal trend reversal")
    parser.add_argument("--output-dir", help="Write JSON/CSV report bundle")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = EngineConfig()
    if args.fast:
        config = config.fast()
    if args.allow_reversal:
        config.require_terminal_trend_consistency = False
    if args.csv:
        prices = load_csv_prices(args.csv, args.date_column, args.price_column)
        ticker = "CUSTOM"
    else:
        ticker = args.ticker
        prices = fetch_yahoo_prices(ticker, start=args.start)
    score, engine = score_prices(prices, config)
    payload = {"orange_score": score.as_dict(), "engine": compact_engine_summary(engine)}
    if args.output_dir:
        path = write_report_bundle(args.output_dir, ticker, score, engine)
        payload["report"] = str(path)
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(f"Orange Score: {score.score:.1f}/100 — {score.label}")
        print(f"Dominant regime: {engine.clustering.table.iloc[0].display_name}")
        print(f"Regime probability: {engine.clustering.table.iloc[0].probability:.1%}")
        print(f"Forecast confidence: {engine.disagreement['confidence']}")
        print(f"Manifold: {engine.manifold.status}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
