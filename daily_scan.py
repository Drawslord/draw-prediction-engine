"""Fetch today's/upcoming fixtures from football-data.org and write a CSV.
Requires FOOTBALL_DATA_TOKEN. Historical results must be supplied separately.
"""
import os, requests
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "upcoming_fixtures.csv"
TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
if not TOKEN:
    raise SystemExit("Set FOOTBALL_DATA_TOKEN in your environment.")
start = datetime.now(timezone.utc).date()
end = start + timedelta(days=3)
url = "https://api.football-data.org/v4/matches"
headers = {"X-Auth-Token": TOKEN}
params = {"dateFrom": start.isoformat(), "dateTo": end.isoformat()}
resp = requests.get(url, headers=headers, params=params, timeout=30)
resp.raise_for_status()
payload = resp.json()
rows = []
for m in payload.get("matches", []):
    rows.append({
        "Date": m.get("utcDate"),
        "Competition": (m.get("competition") or {}).get("name", "Unknown"),
        "HomeTeam": (m.get("homeTeam") or {}).get("name", ""),
        "AwayTeam": (m.get("awayTeam") or {}).get("name", ""),
    })
OUT.parent.mkdir(exist_ok=True)
pd.DataFrame(rows, columns=["Date","Competition","HomeTeam","AwayTeam"]).to_csv(OUT, index=False)
print(f"Wrote {len(rows)} fixtures to {OUT}")
