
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
}

all_results = []

for filename, competition in SOURCE_FILES.items():
    path = ROOT / filename

    if not path.exists():
        print(f"WARNING: {filename} not found. Skipping.")
        continue

    try:
        raw = pd.read_csv(path, encoding="utf-8-sig")
        clean = normalize_result_columns(raw)
        clean["Competition"] = competition
        all_results.append(clean)

        print(f"{filename}: {len(clean)} matches loaded.")

    except Exception as error:
        print(f"ERROR reading {filename}: {error}")

if not all_results:
    raise SystemExit("No historical results could be loaded.")

history = pd.concat(all_results, ignore_index=True)

history = history.drop_duplicates(
    subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
)

history = history.sort_values("Date")

DATA_DIR.mkdir(parents=True, exist_ok=True)

output = DATA_DIR / "historical_results.csv"
history.to_csv(output, index=False)

print("--------------------------------")
print(f"TOTAL MATCHES: {len(history)}")
print(f"COMPETITIONS: {history['Competition'].nunique()}")
print(f"MASTER DATABASE SAVED: {output}")
