
"""Fetch upcoming fixtures from all competitions
available to the authenticated football-data.org account.
"""

import os
import requests
import pandas as pd

from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "upcoming_fixtures.csv"

TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")

if not TOKEN:
    raise SystemExit("Missing FOOTBALL_DATA_TOKEN.")

# Scan today and the next seven days.
DAYS_AHEAD = int(os.getenv("SCAN_DAYS", "7"))

start = datetime.now(timezone.utc).date()
end = start + timedelta(days=DAYS_AHEAD + 1)

url = "https://api.football-data.org/v4/matches"

headers = {
    "X-Auth-Token": TOKEN
}

params = {
    "dateFrom": start.isoformat(),
    "dateTo": end.isoformat()
}

# Request fixtures
try:
    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=30
    )
except requests.exceptions.RequestException as error:
    raise SystemExit(f"Network error: {error}")

# Show the actual API error if the request fails
if response.status_code != 200:
    raise SystemExit(
        f"API returned {response.status_code}: {response.text}"
    )

payload = response.json()

# Collect upcoming fixtures
rows = []

for match in payload.get("matches", []):
    status = match.get("status", "")

    if status not in ("SCHEDULED", "TIMED"):
        continue

    rows.append({
        "Date": match.get("utcDate"),
        "Competition": (
            match.get("competition") or {}
        ).get("name", "Unknown"),
        "HomeTeam": (
            match.get("homeTeam") or {}
        ).get("name", ""),
        "AwayTeam": (
            match.get("awayTeam") or {}
        ).get("name", "")
    })

columns = [
    "Date",
    "Competition",
    "HomeTeam",
    "AwayTeam"
]

fixtures = pd.DataFrame(rows, columns=columns)

if not fixtures.empty:
    fixtures = fixtures.drop_duplicates()
    fixtures = fixtures.sort_values("Date")

OUT.parent.mkdir(parents=True, exist_ok=True)

fixtures.to_csv(OUT, index=False)

print(f"Fixtures retrieved: {len(fixtures)}")
print(f"Scan period: {start} to {end}")
print(f"Saved to: {OUT}")
