
from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd


# ============================================================
# MODEL SETTINGS
# ============================================================

REQUIRED_HISTORY = {
    "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"
}

HALF_LIFE_DAYS = 365
RECENT_MATCHES = 8
RECENT_HALF_LIFE_DAYS = 45

PRIOR_MATCHES = 8
RECENT_PRIOR_MATCHES = 4

MIN_TEAM_MATCHES = 5
MIN_COMPETITION_MATCHES = 60

DIXON_COLES_RHO = -0.08

VENUE_WEIGHT = 0.65
RECENT_WEIGHT = 0.35

MIN_LAMBDA = 0.15
MAX_LAMBDA = 4.2


# ============================================================
# TEAM NAME ALIASES
# ============================================================

TEAM_ALIAS_GROUPS = [
    ["Bayern Munich", "FC Bayern München", "FC Bayern Munich"],
    ["Werder Bremen", "SV Werder Bremen"],
    ["Inter Milan", "FC Internazionale Milano", "Internazionale"],
    ["AC Milan", "Milan"],
    ["Lazio", "SS Lazio"],
    ["Roma", "AS Roma"],
    ["Napoli", "SSC Napoli"],
    ["Juventus", "Juventus FC"],
    ["Manchester United", "Manchester United FC"],
    ["Manchester City", "Manchester City FC"],
    ["Newcastle United", "Newcastle United FC", "Newcastle"],
    ["Tottenham", "Tottenham Hotspur", "Tottenham Hotspur FC"],
    ["West Brom", "West Bromwich Albion", "West Bromwich Albion FC"],
    ["Brighton", "Brighton & Hove Albion", "Brighton & Hove Albion FC"],
    ["Nottingham Forest", "Nottingham Forest FC"],
    ["Wolves", "Wolverhampton Wanderers", "Wolverhampton Wanderers FC"],
    ["Leeds", "Leeds United", "Leeds United FC"],
    ["Bournemouth", "AFC Bournemouth"],
    ["Sheffield United", "Sheffield United FC"],
    ["Cardiff", "Cardiff City", "Cardiff City FC"],
    ["QPR", "Queens Park Rangers", "Queens Park Rangers FC"],
    ["Ajax", "AFC Ajax"],
    ["AZ", "AZ Alkmaar"],
    ["PSV", "PSV Eindhoven"],
    ["Feyenoord", "Feyenoord Rotterdam"],
    ["Twente", "FC Twente", "FC Twente '65"],
    ["Atletico Madrid", "Club Atlético de Madrid", "Atlético Madrid"],
    ["Real Sociedad", "Real Sociedad de Fútbol"],
    ["Espanyol", "RCD Espanyol de Barcelona"],
]


# ============================================================
# COMPETITION NAME ALIASES
# ============================================================

COMPETITION_ALIAS_GROUPS = [
    ["English Premier League", "Premier League"],
    ["English Championship", "Championship"],
    ["English League One", "League One"],
    ["Spanish La Liga", "Primera Division", "La Liga"],
    ["Spanish Segunda Division", "Segunda Division", "LaLiga 2"],
    ["German Bundesliga", "Germany Bundesliga", "Bundesliga"],
    ["Italian Serie A", "Italy Serie A", "Serie A"],
    ["Dutch Eredivisie", "Netherlands Eredivisie", "Eredivisie"],
    ["Scottish League", "Scottish Premiership", "Premiership"],
]


# ============================================================
# NAME NORMALISATION
# ============================================================

def _clean_name(value):
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(
        c for c in value if not unicodedata.combining(c)
    )

    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9 ]", " ", value)
    value = re.sub(r"\s+", " ", value)

    removable = {
        "fc", "cf", "afc", "sc", "ac", "club"
    }

    return " ".join(
        word for word in value.split()
        if word not in removable
    )


def _competition_key(value):
    target = _clean_name(value)

    for group in COMPETITION_ALIAS_GROUPS:
        keys = {_clean_name(name) for name in group}

        if target in keys:
            return _clean_name(group[0])

    return target


def _alias_group_map():
    result = {}

    for group in TEAM_ALIAS_GROUPS:
        group_key = _clean_name(group[0])

        for name in group:
            result[_clean_name(name)] = group_key

    return result


def _resolve_team(name, known_names):
    target = _clean_name(name)

    normalized = {}

    for known in known_names:
        normalized.setdefault(
            _clean_name(known), []
        ).append(known)

    aliases = _alias_group_map()
    target_key = aliases.get(target, target)

    if target in normalized:
        if len(normalized[target]) == 1:
            return normalized[target][0], "Exact"

        return None, "Ambiguous"

    alias_candidates = []

    for key, originals in normalized.items():
        known_key = aliases.get(key, key)

        if known_key == target_key:
            alias_candidates.extend(originals)

    alias_candidates = list(set(alias_candidates))

    if len(alias_candidates) == 1:
        return alias_candidates[0], "Alias"

    if len(alias_candidates) > 1:
        return None, "Ambiguous"

    candidates = []

    for key, originals in normalized.items():
        if len(originals) != 1:
            continue

        known_key = aliases.get(key, key)

        score = SequenceMatcher(
            None, target_key, known_key
        ).ratio()

        candidates.append((score, originals[0]))

    candidates.sort(reverse=True)

    if not candidates:
        return None, "Unknown"

    best_score, best_name = candidates[0]

    second_score = (
        candidates[1][0] if len(candidates) > 1 else 0
    )

    if (
        best_score >= 0.90
        and best_score - second_score >= 0.05
    ):
        return best_name, "Fuzzy"

    return None, "Unknown"


# ============================================================
# HISTORICAL DATE PARSING
# ============================================================

def _parse_historical_dates(values):
    """
    Parse ISO dates explicitly to prevent day/month swapping.

    ISO examples:
        2025-08-09
        2025-08-09 00:00:00
        2025-08-09T00:00:00+00:00

    Non-ISO dates retain day-first parsing.
    """

    date_values = values.astype("string").str.strip()

    iso_mask = date_values.str.match(
        r"^\d{4}-\d{2}-\d{2}(?:$|[T ])",
        na=False
    )

    parsed_dates = pd.Series(
        pd.NaT,
        index=values.index,
        dtype="datetime64[ns, UTC]"
    )

    if iso_mask.any():
        parsed_dates.loc[iso_mask] = pd.to_datetime(
            date_values.loc[iso_mask],
            format="ISO8601",
            errors="coerce",
            utc=True
        )

    if (~iso_mask).any():
        parsed_dates.loc[~iso_mask] = pd.to_datetime(
            date_values.loc[~iso_mask],
            dayfirst=True,
            errors="coerce",
            utc=True
        )

    return parsed_dates


# ============================================================
# HISTORICAL DATA NORMALISATION
# ============================================================

def normalize_result_columns(df):
    d = df.copy()

    aliases = {
        "date": "Date",
        "hometeam": "HomeTeam",
        "awayteam": "AwayTeam",
        "fthg": "FTHG",
        "ftag": "FTAG",
        "homegoals": "FTHG",
        "awaygoals": "FTAG",
        "competition": "Competition",
        "league": "Competition",
    }

    rename = {}

    for column in d.columns:
        key = str(column).strip().lower()
        key = key.replace(" ", "").replace("_", "")

        if key in aliases:
            rename[column] = aliases[key]

    d = d.rename(columns=rename)

    missing = REQUIRED_HISTORY - set(d.columns)

    if missing:
        raise ValueError(
            "Historical data is missing columns: "
            + ", ".join(sorted(missing))
        )

    if "Competition" not in d.columns:
        d["Competition"] = "Unknown"

    # FIX: Explicitly parse ISO dates before other date formats.
    d["Date"] = _parse_historical_dates(d["Date"])

    d["FTHG"] = pd.to_numeric(
        d["FTHG"], errors="coerce"
    )

    d["FTAG"] = pd.to_numeric(
        d["FTAG"], errors="coerce"
    )

    d["HomeTeam"] = (
        d["HomeTeam"].fillna("").astype(str).str.strip()
    )

    d["AwayTeam"] = (
        d["AwayTeam"].fillna("").astype(str).str.strip()
    )

    d["Competition"] = (
        d["Competition"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    d = d.dropna(
        subset=["Date", "FTHG", "FTAG"]
    )

    d = d[
        (d["FTHG"] >= 0)
        & (d["FTAG"] >= 0)
        & (d["HomeTeam"] != "")
        & (d["AwayTeam"] != "")
        & (~d["HomeTeam"].str.lower().isin(["nan", "none"]))
        & (~d["AwayTeam"].str.lower().isin(["nan", "none"]))
    ]

    d["FTHG"] = d["FTHG"].astype(int)
    d["FTAG"] = d["FTAG"].astype(int)

    d.loc[
        d["Competition"] == "", "Competition"
    ] = "Unknown"

    return d.sort_values(
        "Date"
    ).reset_index(drop=True)


# ============================================================
# POISSON AND WEIGHTED AVERAGES
# ============================================================

def _poisson_pmf(k, lam):
    if lam <= 0:
        return 0.0

    return (
        math.exp(-lam)
        * (lam ** k)
        / math.factorial(k)
    )


def _weighted_average(
    values,
    weights,
    prior_value,
    prior_weight
):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if len(values) == 0:
        return float(prior_value)

    denominator = weights.sum() + prior_weight

    if denominator <= 0:
        return float(prior_value)

    return float(
        (
            np.sum(values * weights)
            + prior_value * prior_weight
        ) / denominator
    )


# ============================================================
# DATE CUTOFF AND HISTORY PREPARATION
# ============================================================

def _prepare_history(history, as_of=None):
    h = normalize_result_columns(history)

    if as_of is not None:
        cutoff = pd.to_datetime(
            as_of,
            utc=True,
            errors="coerce"
        )

        if pd.isna(cutoff):
            raise ValueError(
                f"Invalid fixture date supplied: {as_of}"
            )

        h = h[h["Date"] < cutoff]

    if h.empty:
        raise ValueError(
            "No historical matches before this fixture date."
        )

    return h.copy()


# ============================================================
# TEAM PROFILES AND RECENT FORM
# ============================================================

def _build_profiles(history, as_of=None):
    h = _prepare_history(history, as_of)

    latest_date = h["Date"].max()

    age_days = (
        latest_date - h["Date"]
    ).dt.total_seconds() / 86400

    h["_weight"] = np.power(
        0.5,
        age_days / HALF_LIFE_DAYS
    )

    league_home = max(
        0.15,
        _weighted_average(
            h["FTHG"],
            h["_weight"],
            1.35,
            0
        )
    )

    league_away = max(
        0.15,
        _weighted_average(
            h["FTAG"],
            h["_weight"],
            1.10,
            0
        )
    )

    league_average_team = max(
        0.15,
        (league_home + league_away) / 2
    )

    teams = sorted(
        set(h["HomeTeam"]).union(set(h["AwayTeam"]))
    )

    profiles = {}

    for team in teams:
        home = h[h["HomeTeam"] == team].copy()
        away = h[h["AwayTeam"] == team].copy()

        home_attack = _weighted_average(
            home["FTHG"],
            home["_weight"],
            league_home,
            PRIOR_MATCHES
        )

        home_defence = _weighted_average(
            home["FTAG"],
            home["_weight"],
            league_away,
            PRIOR_MATCHES
        )

        away_attack = _weighted_average(
            away["FTAG"],
            away["_weight"],
            league_away,
            PRIOR_MATCHES
        )

        away_defence = _weighted_average(
            away["FTHG"],
            away["_weight"],
            league_home,
            PRIOR_MATCHES
        )

        team_matches = pd.concat(
            [
                home.assign(
                    GoalsFor=home["FTHG"],
                    GoalsAgainst=home["FTAG"]
                ),
                away.assign(
                    GoalsFor=away["FTAG"],
                    GoalsAgainst=away["FTHG"]
                )
            ],
            ignore_index=True
        )

        team_matches = team_matches.sort_values(
            "Date"
        ).tail(RECENT_MATCHES).copy()

        if not team_matches.empty:
            recent_latest = team_matches["Date"].max()

            recent_age = (
                recent_latest - team_matches["Date"]
            ).dt.total_seconds() / 86400

            recent_weights = np.power(
                0.5,
                recent_age / RECENT_HALF_LIFE_DAYS
            )

            recent_scored = _weighted_average(
                team_matches["GoalsFor"],
                recent_weights,
                league_average_team,
                RECENT_PRIOR_MATCHES
            )

            recent_conceded = _weighted_average(
                team_matches["GoalsAgainst"],
                recent_weights,
                league_average_team,
                RECENT_PRIOR_MATCHES
            )

        else:
            recent_scored = league_average_team
            recent_conceded = league_average_team

        profiles[team] = {
            "home_attack": home_attack,
            "home_defence": home_defence,
            "away_attack": away_attack,
            "away_defence": away_defence,
            "recent_scored": recent_scored,
            "recent_conceded": recent_conceded,
            "home_matches": len(home),
            "away_matches": len(away),
            "total_matches": len(home) + len(away)
        }

    return (
        profiles,
        league_home,
        league_away,
        league_average_team,
        h
    )


# ============================================================
# DIXON-COLES SCORE PROBABILITY MATRIX
# ============================================================

def _match_rates(
    home_lambda,
    away_lambda,
    max_goals=10
):
    if not isinstance(max_goals, int) or max_goals < 3:
        raise ValueError(
            "max_goals must be an integer of at least 3."
        )

    matrix = np.zeros(
        (max_goals + 1, max_goals + 1)
    )

    rho = DIXON_COLES_RHO

    for home_goals in range(max_goals + 1):
        for away_goals in range(max_goals + 1):

            probability = (
                _poisson_pmf(home_goals, home_lambda)
                * _poisson_pmf(away_goals, away_lambda)
            )

            if home_goals == 0 and away_goals == 0:
                tau = (
                    1 - home_lambda * away_lambda * rho
                )

            elif home_goals == 0 and away_goals == 1:
                tau = 1 + home_lambda * rho

            elif home_goals == 1 and away_goals == 0:
                tau = 1 + away_lambda * rho

            elif home_goals == 1 and away_goals == 1:
                tau = 1 - rho

            else:
                tau = 1.0

            matrix[home_goals, away_goals] = (
                probability * max(0.01, tau)
            )

    total = matrix.sum()

    if total <= 0:
        raise ValueError(
            "Unable to calculate score probabilities."
        )

    matrix /= total

    return matrix


# ============================================================
# ERROR RESPONSE
# ============================================================

def _unavailable_prediction(
    message,
    matches_used=0,
    competition_used="UNAVAILABLE"
):
    return {
        "home_prob": None,
        "draw_prob": None,
        "away_prob": None,
        "home_lambda": None,
        "away_lambda": None,
        "top_draw_scores": [],
        "matches_used": matches_used,
        "home_matches": 0,
        "away_matches": 0,
        "team_match_status": message,
        "competition_used": competition_used,
        "selection": "DATA CHECK REQUIRED"
    }


# ============================================================
# MAIN MATCH PREDICTION
# ============================================================

def predict_match(
    history,
    home,
    away,
    max_goals=10,
    competition=None,
    as_of=None
):
    h = _prepare_history(history, as_of)

    selected_history = h
    competition_used = "All available competitions"

    if (
        competition is not None
        and str(competition).strip()
        and str(competition).strip().lower() != "nan"
    ):
        comp_key = _competition_key(competition)

        comp_rows = h[
            h["Competition"].apply(
                _competition_key
            ) == comp_key
        ]

        if len(comp_rows) < MIN_COMPETITION_MATCHES:
            return _unavailable_prediction(
                (
                    "Insufficient historical data for competition: "
                    + str(competition)
                ),
                matches_used=len(comp_rows),
                competition_used="COMPETITION HISTORY UNAVAILABLE"
            )

        selected_history = comp_rows
        competition_used = str(competition)

    (
        profiles,
        league_home,
        league_away,
        league_average_team,
        used_history
    ) = _build_profiles(selected_history, as_of)

    known_names = list(profiles.keys())

    matched_home, home_match_type = _resolve_team(
        home,
        known_names
    )

    matched_away, away_match_type = _resolve_team(
        away,
        known_names
    )

    if matched_home is None or matched_away is None:
        missing = []

        if matched_home is None:
            missing.append(
                f"Home team not matched: {home}"
            )

        if matched_away is None:
            missing.append(
                f"Away team not matched: {away}"
            )

        result = _unavailable_prediction(
            "; ".join(missing),
            matches_used=len(used_history),
            competition_used=competition_used
        )

        if matched_home is not None:
            result["home_matches"] = (
                profiles[matched_home]["total_matches"]
            )

        if matched_away is not None:
            result["away_matches"] = (
                profiles[matched_away]["total_matches"]
            )

        return result

    hr = profiles[matched_home]
    ar = profiles[matched_away]

    home_attack_factor = (
        max(0.05, hr["home_attack"] / league_home)
        ** VENUE_WEIGHT
    ) * (
        max(
            0.05,
            hr["recent_scored"] / league_average_team
        ) ** RECENT_WEIGHT
    )

    away_defence_factor = (
        max(0.05, ar["away_defence"] / league_home)
        ** VENUE_WEIGHT
    ) * (
        max(
            0.05,
            ar["recent_conceded"] / league_average_team
        ) ** RECENT_WEIGHT
    )

    home_lambda = (
        league_home
        * home_attack_factor
        * away_defence_factor
    )

    away_attack_factor = (
        max(0.05, ar["away_attack"] / league_away)
        ** VENUE_WEIGHT
    ) * (
        max(
            0.05,
            ar["recent_scored"] / league_average_team
        ) ** RECENT_WEIGHT
    )

    home_defence_factor = (
        max(0.05, hr["home_defence"] / league_away)
        ** VENUE_WEIGHT
    ) * (
        max(
            0.05,
            hr["recent_conceded"] / league_average_team
        ) ** RECENT_WEIGHT
    )

    away_lambda = (
        league_away
        * away_attack_factor
        * home_defence_factor
    )

    home_lambda = float(
        np.clip(home_lambda, MIN_LAMBDA, MAX_LAMBDA)
    )

    away_lambda = float(
        np.clip(away_lambda, MIN_LAMBDA, MAX_LAMBDA)
    )

    matrix = _match_rates(
        home_lambda,
        away_lambda,
        max_goals
    )

    p_home = float(
        np.tril(matrix, -1).sum()
    )

    p_draw = float(
        np.trace(matrix)
    )

    p_away = float(
        np.triu(matrix, 1).sum()
    )

    probability_total = p_home + p_draw + p_away

    if probability_total <= 0:
        return _unavailable_prediction(
            "Invalid probability calculation.",
            matches_used=len(used_history),
            competition_used=competition_used
        )

    p_home /= probability_total
    p_draw /= probability_total
    p_away /= probability_total

    score_probs = sorted(
        [
            (i, j, float(matrix[i, j]))
            for i in range(max_goals + 1)
            for j in range(max_goals + 1)
            if i == j
        ],
        key=lambda item: item[2],
        reverse=True
    )

    enough_data = (
        hr["total_matches"] >= MIN_TEAM_MATCHES
        and ar["total_matches"] >= MIN_TEAM_MATCHES
    )

    status = (
        f"Home: {home_match_type}; "
        f"Away: {away_match_type}"
    )

    if not enough_data:
        status += "; LIMITED TEAM HISTORY"

    return {
        "home_prob": p_home,
        "draw_prob": p_draw,
        "away_prob": p_away,
        "home_lambda": home_lambda,
        "away_lambda": away_lambda,
        "top_draw_scores": score_probs[:3],
        "matches_used": len(used_history),
        "home_matches": hr["total_matches"],
        "away_matches": ar["total_matches"],
        "team_match_status": status,
        "competition_used": competition_used,
        "selection": (
            "MODEL ESTIMATE"
            if enough_data
            else "LIMITED DATA"
        )
    }


# ============================================================
# FIXTURE SCANNING
# ============================================================

def scan_fixtures(
    history,
    fixtures,
    min_draw=0.33
):
    f = fixtures.copy()

    required = {
        "HomeTeam",
        "AwayTeam"
    }

    if not required.issubset(f.columns):
        raise ValueError(
            "Fixtures need HomeTeam and AwayTeam columns."
        )

    rows = []

    for row in f.itertuples(index=False):
        home = str(row.HomeTeam).strip()
        away = str(row.AwayTeam).strip()

        date = getattr(row, "Date", None)
        competition = getattr(
            row, "Competition", None
        )

        fixture_date = pd.to_datetime(
            date,
            utc=True,
            errors="coerce"
        )

        if pd.isna(fixture_date):
            pred = _unavailable_prediction(
                "Missing or invalid fixture date."
            )

        else:
            pred = predict_match(
                history,
                home,
                away,
                competition=competition,
                as_of=fixture_date
            )

        if pred["draw_prob"] is None:
            rows.append({
                "Date": date,
                "Competition": (
                    competition
                    if competition is not None
                    else "Unknown"
                ),
                "HomeTeam": home,
                "AwayTeam": away,
                "HomeWin%": None,
                "Draw%": None,
                "AwayWin%": None,
                "ExpectedGoals": "Unavailable",
                "TopDrawScores": "Unavailable",
                "MatchesUsed": pred["matches_used"],
                "HomeTeamMatches": pred["home_matches"],
                "AwayTeamMatches": pred["away_matches"],
                "TeamMatchStatus": pred["team_match_status"],
                "Selection": "DATA CHECK REQUIRED"
            })

            continue

        rows.append({
            "Date": date,
            "Competition": (
                competition
                if competition is not None
                else "Unknown"
            ),
            "HomeTeam": home,
            "AwayTeam": away,
            "HomeWin%": round(
                pred["home_prob"] * 100, 1
            ),
            "Draw%": round(
                pred["draw_prob"] * 100, 1
            ),
            "AwayWin%": round(
                pred["away_prob"] * 100, 1
            ),
            "ExpectedGoals": (
                f'{pred["home_lambda"]:.2f} - '
                f'{pred["away_lambda"]:.2f}'
            ),
            "TopDrawScores": ", ".join(
                f"{a}-{b} ({p * 100:.1f}%)"
                for a, b, p in pred["top_draw_scores"]
            ),
            "MatchesUsed": pred["matches_used"],
            "HomeTeamMatches": pred["home_matches"],
            "AwayTeamMatches": pred["away_matches"],
            "TeamMatchStatus": pred["team_match_status"],
            "Selection": (
                "DRAW WATCHLIST"
                if (
                    pred["draw_prob"] >= min_draw
                    and pred["selection"] == "MODEL ESTIMATE"
                )
                else pred["selection"]
            )
        })

    out = pd.DataFrame(rows)

    if not out.empty:
        out = out.sort_values(
            ["Draw%", "Date"],
            ascending=[False, True],
            na_position="last"
        ).reset_index(drop=True)

    return out
