# Draw Prediction Engine — First Version

A phone-friendly Streamlit dashboard for screening football fixtures by estimated draw probability.

## What it does
- Reads historical match results from CSV.
- Reads upcoming fixtures from CSV.
- Estimates 1X2 probabilities using a Poisson goal model plus an Elo-strength signal.
- Calculates draw probability as the sum of equal-score probabilities.
- Ranks fixtures by draw probability and exports a CSV report.
- Includes a daily fixture-fetch script using football-data.org.

## Important limitations
This is a working baseline, not a proven betting system. It does not yet use injuries, confirmed lineups, xG feeds, referee data, weather, or live odds. The initial probability blend and thresholds require backtesting and calibration. Never interpret a high estimated probability as certainty.

## Data format

Historical results CSV must contain:
`Date,HomeTeam,AwayTeam,FTHG,FTAG`

Compatible with common Football-Data.co.uk files. Example:
```csv
Date,HomeTeam,AwayTeam,FTHG,FTAG
2025-08-15,Team Alpha,Team Beta,1,1
2025-08-16,Team Gamma,Team Delta,0,0
```

Upcoming fixtures CSV:
`Date,Competition,HomeTeam,AwayTeam`

## Run on your computer

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit. To use it on a phone, deploy the app to a Streamlit-compatible host and open its HTTPS URL.

## Daily automatic fixture scan

1. Register for an API token at https://www.football-data.org/client/register.
2. Copy `.env.example` to `.env` and add your token.
3. Put historical results in `data/historical_results.csv`.
4. Install dependencies and run:

```bash
# Windows PowerShell
$env:FOOTBALL_DATA_TOKEN="your_token"
python run_daily.py

# macOS/Linux
export FOOTBALL_DATA_TOKEN="your_token"
python run_daily.py
```

The API provider's free plan has competition and request limits. It will not provide every lower division or every international fixture. For broad worldwide coverage, a paid data provider or additional league feeds will be needed.

## Deployment and scheduling

For a persistent web dashboard, deploy this repository to Streamlit Community Cloud or another host that supports Streamlit. Add `FOOTBALL_DATA_TOKEN` as a secret/environment variable.

For unattended daily scans, use a persistent scheduler (cron, GitHub Actions, or a hosted job). A web app alone does not guarantee that a scan runs while the app is asleep. Keep historical CSV data current and review the generated report.

## Next development stages
1. League-specific historical training and walk-forward backtesting.
2. Probability calibration and Brier/RPS/log-loss reports.
3. Market odds integration and margin removal.
4. xG, injuries and lineup data where licensed feeds are available.
5. A persistent database and scheduled notification delivery.
