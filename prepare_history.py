
from pathlib import Path
import pandas as pd

from engine import normalize_result_columns

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

SOURCE_FILES = {
    "E0.csv": "English Premier League",
    "E1.csv": "English Championship",
    "E2.csv": "English League One",
    "SP1.csv": "Spanish La Liga",
    "SP2.csv": "Spanish Segunda Division",
    "SC0.csv": "Scottish League",
    "D1.csv": "German Bundesliga",
    "I1.csv": "Italian Serie A",
    "N1.csv": "Dutch Eredivisie",
}

all_results = []
failed_files = []
missing_files = []

for filename, competition in SOURCE_FILES.items():
    path = ROOT / filename

    if not path.exists():
        print(f"WARNING: {filename} not found.")
        missing_files.append(filename)
        continue

    try:
        raw = pd.read_csv(
            path,
            encoding="utf-8-sig",
            low_memory=False
        )

        clean = normalize_result_columns(raw)

        clean["Competition"] = competition

        before = len(clean)

        clean = clean.dropna(
            subset=[
                "Date",
                "HomeTeam",
                "AwayTeam",
                "FTHG",
                "FTAG"
            ]
        ).copy()

        clean["FTHG"] = pd.to_numeric(
            clean["FTHG"], errors="coerce"
        )

        clean["FTAG"] = pd.to_numeric(
            clean["FTAG"], errors="coerce"
        )

        clean = clean.dropna(
            subset=["FTHG", "FTAG"]
        ).copy()

        clean = clean[
            (clean["FTHG"] >= 0)
            & (clean["FTAG"] >= 0)
        ].copy()

        clean["FTHG"] = clean["FTHG"].astype(int)
        clean["FTAG"] = clean["FTAG"].astype(int)

        if clean.empty:
            raise ValueError(
                "No valid completed matches found."
            )

        print(
            f"SUCCESS: {filename} | "
            f"{competition} | "
            f"{len(clean)} valid matches | "
            f"{before - len(clean)} invalid rows removed"
        )

        print(
            f"DATE RANGE: "
            f"{clean['Date'].min().date()} to "
            f"{clean['Date'].max().date()}"
        )

        all_results.append(clean)

    except Exception as error:
        print(f"ERROR: {filename}: {error}")
        failed_files.append(filename)

if not all_results:
    raise SystemExit(
        "No historical results could be loaded."
    )

history = pd.concat(
    all_results,
    ignore_index=True
)

history = history.drop_duplicates(
    subset=[
        "Competition",
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG"
    ]
)

history = history.sort_values(
    ["Competition", "Date"]
).reset_index(drop=True)

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output = DATA_DIR / "historical_results.csv"

history.to_csv(
    output,
    index=False
)

print("--------------------------------")
print(f"TOTAL MATCHES: {len(history)}")
print(
    f"COMPETITIONS LOADED: "
    f"{history['Competition'].nunique()}"
)
print(f"MASTER DATABASE SAVED: {output}")

print("--------------------------------")
print("MATCHES PER COMPETITION:")

print(
    history.groupby("Competition")
    .size()
    .to_string()
)

if missing_files:
    print("MISSING FILES:", ", ".join(missing_files))

if failed_files:
    print("FAILED FILES:", ", ".join(failed_files))

if missing_files or failed_files:
    print("WARNING: DATABASE IS INCOMPLETE.")
else:
    print("SUCCESS: ALL NINE SOURCE FILES PROCESSED.")
    print("\n--- MANCHESTER UNITED CHECK ---")

teams = sorted(
    set(history["HomeTeam"].dropna().astype(str)) |
    set(history["AwayTeam"].dropna().astype(str))
)

for team in teams:
    if "nottingham" in team.lower() or "forest" in team.lower():
        print(team)

print("--- END CHECK ---") 
