"""One-shot daily workflow: fetch fixtures, scan them, save ranked report."""
import os
from pathlib import Path
import pandas as pd
from daily_scan import OUT
from engine import normalize_result_columns, scan_fixtures

ROOT = Path(__file__).parent
history_path = ROOT / "data" / "historical_results.csv"
if not history_path.exists():
    raise SystemExit("Place historical results at data/historical_results.csv first.")
history = normalize_result_columns(pd.read_csv(history_path))
fixtures = pd.read_csv(OUT)
if fixtures.empty:
    print("No fixtures returned for the scan window.")
else:
    result = scan_fixtures(history, fixtures, float(os.getenv("MIN_DRAW_PROB", "0.33")))
    report = ROOT / "data" / "latest_draw_report.csv"
    result.to_csv(report, index=False)
    print(result.to_string(index=False))
    print(f"Saved report to {report}")
