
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

    # Build the target competition's own profiles and averages.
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

    # Keep a cache of adjusted profiles for promoted/relegated teams.
    fallback_cache = {}

    def get_cross_competition_profile(team_name):
        if team_name in fallback_cache:
            return fallback_cache[team_name]

        team_rows = h[
            (h["HomeTeam"] == team_name)
            | (h["AwayTeam"] == team_name)
        ].sort_values("Date")

        if team_rows.empty:
            return None

        # Use the team's most recent historical competition.
        previous_competition = team_rows.iloc[-1]["Competition"]
        previous_key = _competition_key(previous_competition)

        previous_history = h[
            h["Competition"].apply(
                _competition_key
            ) == previous_key
        ]

        if len(previous_history) < MIN_TEAM_MATCHES:
            return None

        (
            previous_profiles,
            previous_home,
            previous_away,
            previous_average,
            _
        ) = _build_profiles(previous_history, as_of)

        previous_name, _ = _resolve_team(
            team_name,
            list(previous_profiles.keys())
        )

        if previous_name is None:
            return None

        profile = previous_profiles[previous_name].copy()

        # Adjust the previous competition's goal rates
        # to the target competition's average scoring level.
        home_scale = league_home / max(previous_home, 0.15)
        away_scale = league_away / max(previous_away, 0.15)
        overall_scale = (
            league_average_team
            / max(previous_average, 0.15)
        )

        profile["home_attack"] *= home_scale
        profile["home_defence"] *= away_scale
        profile["away_attack"] *= away_scale
        profile["away_defence"] *= home_scale

        profile["recent_scored"] *= overall_scale
        profile["recent_conceded"] *= overall_scale

        fallback_cache[team_name] = profile

        return profile

    # If a team is absent from the target competition,
    # search its historical records in other competitions.
    if matched_home is None:
        all_names = sorted(
            set(h["HomeTeam"]).union(set(h["AwayTeam"]))
        )

        cross_home, cross_type = _resolve_team(
            home,
            all_names
        )

        if cross_home is not None:
            cross_profile = get_cross_competition_profile(
                cross_home
            )

            if cross_profile is not None:
                matched_home = cross_home
                profiles[cross_home] = cross_profile
                home_match_type = (
                    "Cross-competition history adjusted"
                )

    if matched_away is None:
        all_names = sorted(
            set(h["HomeTeam"]).union(set(h["AwayTeam"]))
        )

        cross_away, cross_type = _resolve_team(
            away,
            all_names
        )

        if cross_away is not None:
            cross_profile = get_cross_competition_profile(
                cross_away
            )

            if cross_profile is not None:
                matched_away = cross_away
                profiles[cross_away] = cross_profile
                away_match_type = (
                    "Cross-competition history adjusted"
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
