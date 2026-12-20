
from pathlib import Path
import math

import pandas as pd

from engine import normalize_result_columns, predict_match


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

HISTORY_FILE = DATA_DIR / "historical_results.csv"
MATCH_REPORT = DATA_DIR / "backtest_report.csv"
SUMMARY_REPORT = DATA_DIR / "backtest_summary.csv"

TRAINING_SHARE = 0.80
MIN_HISTORY = 60
DRAW_THRESHOLD = 0.30

EXPECTED_LATEST_DATE = pd.Timestamp(
    "2026-05-31", tz="UTC"
)


def evaluate_group(group, full_history, competition):
    group = group.sort_values("Date").copy()

    dates = sorted(group["Date"].dropna().unique())

    if len(dates) < 5:
        return [], 0

    split_index = int(len(dates) * TRAINING_SHARE)
    split_index = max(1, min(split_index, len(dates) - 1))

    test_start_date = pd.Timestamp(dates[split_index])

    predictions = []
    skipped = 0

    test_matches = group[
        group["Date"] >= test_start_date
    ]

    print(
        f"TEST PERIOD: {competition} | "
        f"{test_start_date.date()} to "
        f"{test_matches['Date'].max().date()} | "
        f"{len(test_matches)} matches"
    )

    for _, match in test_matches.iterrows():
        match_date = match["Date"]

        training_history = full_history[
            full_history["Date"] < match_date
        ].copy()

        prediction = predict_match(
            training_history,
            match["HomeTeam"],
            match["AwayTeam"],
            competition=competition,
            as_of=match_date
        )

        if prediction["draw_prob"] is None:
            skipped += 1
            continue

        actual_draw = int(
            match["FTHG"] == match["FTAG"]
        )

        draw_probability = float(
            prediction["draw_prob"]
        )

        draw_probability = max(
            0.000001,
            min(0.999999, draw_probability)
        )

        predictions.append({
            "Date": match_date,
            "Competition": competition,
            "HomeTeam": match["HomeTeam"],
            "AwayTeam": match["AwayTeam"],
            "ActualScore": (
                f'{match["FTHG"]}-{match["FTAG"]}'
            ),
            "ActualDraw": actual_draw,
            "PredictedDraw%": round(
                draw_probability * 100, 2
            ),
            "HomeWin%": round(
                prediction["home_prob"] * 100, 2
            ),
            "AwayWin%": round(
                prediction["away_prob"] * 100, 2
            ),
            "MatchesUsed": prediction["matches_used"],
            "TeamMatchStatus": prediction["team_match_status"]
        })

    return predictions, skipped


def calculate_summary(results):
    rows = []

    for competition, group in results.groupby("Competition"):
        actual = group["ActualDraw"].astype(float)

        probability = (
            group["PredictedDraw%"].astype(float) / 100
        )

        brier = ((probability - actual) ** 2).mean()

        log_loss = -(
            actual * probability.map(math.log)
            + (1 - actual) * (1 - probability).map(math.log)
        ).mean()

        selected = group[
            group["PredictedDraw%"] >= DRAW_THRESHOLD * 100
        ]

        rows.append({
            "Competition": competition,
            "TestedMatches": len(group),
            "ActualDraws": int(actual.sum()),
            "ActualDrawRate%": round(
                actual.mean() * 100, 2
            ),
            "AveragePredictedDraw%": round(
                probability.mean() * 100, 2
            ),
            "BrierScore": round(brier, 4),
            "LogLoss": round(log_loss, 4),
            "DrawPicksAt30%": len(selected),
            "CorrectDrawPicksAt30%": int(
                selected["ActualDraw"].sum()
            ),
            "PrecisionAt30%": (
                round(
                    selected["ActualDraw"].mean() * 100, 2
                )
                if len(selected) else None
            )
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# DIAGNOSTIC CHECK 1: EXACT FILE BEING READ
# --------------------------------------------------

print("================================")
print("BACKTEST FILE DIAGNOSTICS")
print("================================")

print(f"SCRIPT LOCATION: {Path(__file__).resolve()}")
print(f"DATABASE LOCATION: {HISTORY_FILE.resolve()}")

if not HISTORY_FILE.exists():
    raise SystemExit(
        "Historical database not found: "
        "run prepare_history.py first."
    )

print(f"DATABASE SIZE: {HISTORY_FILE.stat().st_size} bytes")


# --------------------------------------------------
# DIAGNOSTIC CHECK 2: RAW CSV BEFORE NORMALIZATION
# --------------------------------------------------

raw_history = pd.read_csv(
    HISTORY_FILE,
    low_memory=False
)

print("--------------------------------")
print("RAW CSV CHECK")
print(f"RAW ROW COUNT: {len(raw_history)}")
print(f"RAW COLUMNS: {list(raw_history.columns)}")
print("FIRST 12 RAW DATES:", raw_history["Date"].head(12).tolist())
print("LAST 12 RAW DATES:", raw_history["Date"].tail(12).tolist())

if "Date" not in raw_history.columns:
    raise SystemExit(
        "STOP: The raw CSV does not contain a Date column."
    )

raw_dates = pd.to_datetime(
    raw_history["Date"],
    errors="coerce",
    utc=True
)

valid_raw_dates = raw_dates.dropna()

if valid_raw_dates.empty:
    raise SystemExit(
        "STOP: No valid dates found in the raw CSV."
    )

print(f"RAW EARLIEST DATE: {valid_raw_dates.min()}")
print(f"RAW LATEST DATE: {valid_raw_dates.max()}")

print("--------------------------------")


# --------------------------------------------------
# DIAGNOSTIC CHECK 3: DATE LIMIT BEFORE NORMALIZATION
# --------------------------------------------------

if valid_raw_dates.max() > EXPECTED_LATEST_DATE:
    raise SystemExit(
        "STOP: RAW CSV CONTAINS DATES AFTER "
        "31 MAY 2026. The file being read is not "
        "the expected historical database."
    )


# --------------------------------------------------
# NORMALIZE HISTORICAL DATABASE
# --------------------------------------------------

history = normalize_result_columns(raw_history)

if "Competition" not in history.columns:
    raise SystemExit(
        "Competition column is missing from historical data."
    )

history = history.dropna(
    subset=[
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG"
    ]
).copy()

history["FTHG"] = pd.to_numeric(
    history["FTHG"], errors="coerce"
)

history["FTAG"] = pd.to_numeric(
    history["FTAG"], errors="coerce"
)

history = history.dropna(
    subset=["FTHG", "FTAG"]
).copy()

history = history.sort_values(
    "Date"
).reset_index(drop=True)

if history.empty:
    raise SystemExit(
        "Historical database contains no valid matches."
    )


# --------------------------------------------------
# DIAGNOSTIC CHECK 4: AFTER NORMALIZATION
# --------------------------------------------------

print("NORMALIZED DATABASE CHECK")
print(f"NORMALIZED ROW COUNT: {len(history)}")
print(f"NORMALIZED EARLIEST DATE: {history['Date'].min()}")
print(f"NORMALIZED LATEST DATE: {history['Date'].max()}")

if history["Date"].max() > EXPECTED_LATEST_DATE:
    raise SystemExit(
        "STOP: NORMALIZED DATABASE CONTAINS "
        "DATES AFTER 31 MAY 2026."
    )

print("--------------------------------")
print("DATABASE CHECK PASSED")
print("PROCEEDING WITH CHRONOLOGICAL BACKTEST")
print("--------------------------------")


# --------------------------------------------------
# RUN BACKTEST
# --------------------------------------------------

all_predictions = []
total_skipped = 0

for competition, group in history.groupby("Competition"):

    if len(group) < MIN_HISTORY:
        print(
            f"SKIPPED: {competition} "
            f"has only {len(group)} matches."
        )
        continue

    predictions, skipped = evaluate_group(
        group,
        history,
        competition
    )

    all_predictions.extend(predictions)
    total_skipped += skipped

    print(
        f"{competition}: "
        f"{len(predictions)} tested, "
        f"{skipped} skipped."
    )


if not all_predictions:
    raise SystemExit(
        "No matches could be backtested. "
        "Check historical data and competition names."
    )


report = pd.DataFrame(all_predictions)

report = report.sort_values(
    ["Competition", "Date"]
).reset_index(drop=True)

summary = calculate_summary(report)

DATA_DIR.mkdir(parents=True, exist_ok=True)

report.to_csv(MATCH_REPORT, index=False)
summary.to_csv(SUMMARY_REPORT, index=False)

print("--------------------------------")
print("BACKTEST COMPLETED")
print(f"TESTED MATCHES: {len(report)}")
print(f"SKIPPED MATCHES: {total_skipped}")
print(f"FIRST TEST DATE: {report['Date'].min().date()}")
print(f"LAST TEST DATE: {report['Date'].max().date()}")
print(f"MATCH REPORT: {MATCH_REPORT}")
print(f"SUMMARY REPORT: {SUMMARY_REPORT}")
print("--------------------------------")
print(summary.to_string(index=False))
