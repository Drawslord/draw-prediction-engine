from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
import pandas as pd

REQUIRED_HISTORY = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}

def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def normalize_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept common football-data.co.uk column names or normalized names."""
    d = df.copy()
    aliases = {
        "date": "Date", "hometeam": "HomeTeam", "awayteam": "AwayTeam",
        "fthg": "FTHG", "ftag": "FTAG", "home_goals": "FTHG",
        "away_goals": "FTAG", "competition": "Competition", "league": "Competition"
    }
    rename = {}
    for c in d.columns:
        key = str(c).strip().lower().replace(" ", "").replace("_", "")
        if key in aliases:
            rename[c] = aliases[key]
    d = d.rename(columns=rename)
    missing = REQUIRED_HISTORY - set(d.columns)
    if missing:
        raise ValueError("Historical data is missing columns: " + ", ".join(sorted(missing)))
    d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce", utc=True)
    d["FTHG"] = pd.to_numeric(d["FTHG"], errors="coerce")
    d["FTAG"] = pd.to_numeric(d["FTAG"], errors="coerce")
    d = d.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    d = d[(d.FTHG >= 0) & (d.FTAG >= 0)]
    d["FTHG"] = d["FTHG"].astype(int)
    d["FTAG"] = d["FTAG"].astype(int)
    return d.sort_values("Date")

def _elo_ratings(history: pd.DataFrame, home_advantage: float = 55, k: float = 22):
    ratings = defaultdict(lambda: 1500.0)
    for row in history.itertuples():
        h, a = row.HomeTeam, row.AwayTeam
        hg, ag = int(row.FTHG), int(row.FTAG)
        expected_h = 1 / (1 + 10 ** ((ratings[a] - (ratings[h] + home_advantage)) / 400))
        if hg > ag:
            actual_h = 1.0
        elif hg == ag:
            actual_h = 0.5
        else:
            actual_h = 0.0
        margin = max(1.0, math.log1p(abs(hg-ag)) * 2.0)
        change = k * margin * (actual_h - expected_h)
        ratings[h] += change
        ratings[a] -= change
    return ratings

def _team_rates(history: pd.DataFrame, lookback: int = 30):
    # Recency-weighted rates, with league-average shrinkage for sparse teams.
    h = history.tail(max(lookback * 30, 300)).copy()
    if h.empty:
        raise ValueError("No historical matches available.")
    league_home = max(0.15, h.FTHG.mean())
    league_away = max(0.15, h.FTAG.mean())
    teams = set(h.HomeTeam) | set(h.AwayTeam)
    rates = {}
    for team in teams:
        home = h[h.HomeTeam == team].tail(lookback)
        away = h[h.AwayTeam == team].tail(lookback)
        scored = list(home.FTHG) + list(away.FTAG)
        conceded = list(home.FTAG) + list(away.FTHG)
        # Prior of six matches prevents extreme rates for small samples.
        attack = (sum(scored) + 6 * ((league_home + league_away)/2)) / (len(scored) + 6)
        defense = (sum(conceded) + 6 * ((league_home + league_away)/2)) / (len(conceded) + 6)
        home_scored = (home.FTHG.sum() + 3*league_home)/(len(home)+3)
        home_conceded = (home.FTAG.sum() + 3*league_away)/(len(home)+3)
        away_scored = (away.FTAG.sum() + 3*league_away)/(len(away)+3)
        away_conceded = (away.FTHG.sum() + 3*league_home)/(len(away)+3)
        rates[team] = dict(attack=attack, defense=defense, hs=home_scored,
                           hc=home_conceded, aws=away_scored, awc=away_conceded)
    return rates, league_home, league_away


def predict_match(history: pd.DataFrame, home: str, away: str, max_goals: int = 10):
    """Estimate 1X2 probabilities using Poisson and Elo."""

    hist = normalize_result_columns(history)

    if len(hist) < 30:
        raise ValueError("At least 30 historical matches are recommended.")

    rates, league_home, league_away = _team_rates(hist)
    elo = _elo_ratings(hist)

    avg = (league_home + league_away) / 2

    default_home = {
        "attack": avg, "defense": avg,
        "hs": league_home, "hc": league_away,
        "aws": league_away, "awc": league_home
    }

    default_away = {
        "attack": avg, "defense": avg,
        "hs": league_away, "hc": league_home,
        "aws": league_away, "awc": league_home
    }

    hr = rates.get(home, default_home)
    ar = rates.get(away, default_away)

    home_lambda = max(
        0.15,
        min(
            4.2,
            league_home
            * (hr["hs"] / max(0.15, league_home))
            * (ar["awc"] / max(0.15, league_home))
        )
    )

    away_lambda = max(
        0.15,
        min(
            4.2,
            league_away
            * (ar["aws"] / max(0.15, league_away))
            * (hr["hc"] / max(0.15, league_away))
        )
    )

    home_lambda = 0.75 * home_lambda + 0.25 * league_home
    away_lambda = 0.75 * away_lambda + 0.25 * league_away

    matrix = np.zeros((max_goals + 1, max_goals + 1))

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            matrix[i, j] = (
                _poisson_pmf(i, home_lambda)
                * _poisson_pmf(j, away_lambda)
            )

    matrix /= matrix.sum()

    p_home = float(np.tril(matrix, -1).sum())
    p_draw = float(np.trace(matrix))
    p_away = float(np.triu(matrix, 1).sum())

    rh, ra = elo[home], elo[away]

    elo_home = 1 / (1 + 10 ** ((ra - (rh + 55)) / 400))
    elo_draw = 0.27 * math.exp(-abs((rh + 55) - ra) / 650)

    elo_home_adj = elo_home * (1 - elo_draw)
    elo_away_adj = (1 - elo_home) * (1 - elo_draw)

    probs = (
        np.array([p_home, p_draw, p_away]) * 0.82
        + np.array([elo_home_adj, elo_draw, elo_away_adj]) * 0.18
    )

    probs /= probs.sum()

    scores = sorted(
        [
            (i, j, float(matrix[i, j]))
            for i in range(max_goals + 1)
            for j in range(max_goals + 1)
            if i == j
        ],
        key=lambda x: x[2],
        reverse=True
    )

    return {
        "home_prob": float(probs[0]),
        "draw_prob": float(probs[1]),
        "away_prob": float(probs[2]),
        "home_lambda": home_lambda,
        "away_lambda": away_lambda,
        "top_draw_scores": scores[:3],
        "elo_home": rh,
        "elo_away": ra,
        "matches_used": len(hist)
    }


def scan_fixtures(history: pd.DataFrame, fixtures: pd.DataFrame, min_draw: float = .33):
    f = fixtures.copy()
    required = {"HomeTeam", "AwayTeam"}
    if not required.issubset(f.columns):
        raise ValueError("Fixtures need HomeTeam and AwayTeam columns.")
    rows = []
    for row in f.itertuples():
        home, away = str(row.HomeTeam), str(row.AwayTeam)
        pred = predict_match(history, home, away)
        item = {
            "Date": getattr(row, "Date", ""),
            "Competition": getattr(row, "Competition", "Unknown"),
            "HomeTeam": home, "AwayTeam": away,
            "HomeWin%": round(pred["home_prob"]*100, 1),
            "Draw%": round(pred["draw_prob"]*100, 1),
            "AwayWin%": round(pred["away_prob"]*100, 1),
            "ExpectedGoals": f'{pred["home_lambda"]:.2f} - {pred["away_lambda"]:.2f}',
            "TopDrawScores": ", ".join(f"{a}-{b} ({p*100:.1f}%)" for a,b,p in pred["top_draw_scores"]),
            "MatchesUsed": pred["matches_used"],
            "Selection": "DRAW WATCHLIST" if pred["draw_prob"] >= min_draw else "Not shortlisted"
        }
        rows.append(item)
    out = pd.DataFrame(rows)
    return out.sort_values(["Draw%", "Date"], ascending=[False, True]) if not out.empty else out
