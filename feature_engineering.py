"""
Feature Engineering for PGA Tour Top-5 Prediction Model
=========================================================
Builds temporal-safe features from scraped stats and tournament results.
All features use ONLY data available BEFORE the target tournament to
prevent data leakage.

Feature Categories:
    1. Prior-Season Stats      — SG categories, driving, putting, scoring
    2. Recent Form             — Rolling performance over last N events
    3. Course History           — Player's track record at the venue
    4. Tournament Tier         — Major vs regular event context
    5. FedEx Cup Power Score   — Composite player ranking
"""

import pandas as pd
import numpy as np
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


# ============================================================================
# 1. PRIOR-SEASON STATS (Temporal-safe: use year N-1 for year N)
# ============================================================================

def build_prior_season_features(stats_wide: pd.DataFrame) -> pd.DataFrame:
    """
    Shift seasonal stats forward by one year so that year N predictions
    use year N-1 statistics. This is the primary temporal safety mechanism.

    Args:
        stats_wide: Wide-format stats with columns:
                    [player_name, year, sg_total, sg_putting, ...]

    Returns:
        DataFrame with 'predict_year' column (the year these features
        should be used to predict) and all stat columns.
    """
    if stats_wide.empty:
        return pd.DataFrame()

    df = stats_wide.copy()
    df["predict_year"] = df["year"] + 1  # Shift: 2023 stats → predict 2024
    df = df.drop(columns=["year"])

    # Rename stat columns with prefix for clarity
    stat_cols = [c for c in df.columns if c not in ("player_name", "predict_year")]
    rename_map = {c: f"prev_{c}" for c in stat_cols}
    df = df.rename(columns=rename_map)

    print(f"  [Features] Prior-season stats: {len(df)} player-seasons, {len(stat_cols)} features")
    return df


# ============================================================================
# 2. RECENT FORM (Rolling window over recent tournament results)
# ============================================================================

def build_recent_form_features(
    results: pd.DataFrame,
    windows: list[int] = [3, 5, 10],
) -> pd.DataFrame:
    """
    Calculate rolling performance metrics over recent events.
    For each player-tournament combination, compute stats from their
    PREVIOUS N events (not including the current one).

    Features generated per window:
        - avg_finish_{N}       : Average finish position
        - top5_rate_{N}        : Fraction of Top-5 finishes
        - top10_rate_{N}       : Fraction of Top-10 finishes
        - cut_rate_{N}         : Fraction of cuts made
        - avg_score_to_par_{N} : Average score relative to par

    Args:
        results: Tournament results with columns:
                 [player_name, tournament_name, season_year, date,
                  position_num, top_5, top_10, made_cut, total_to_par]
        windows: List of lookback window sizes

    Returns:
        DataFrame with rolling features per player-tournament
    """
    if results.empty:
        return pd.DataFrame()

    df = results.copy()

    # Ensure proper sorting by date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values(["player_name", "date"])
    else:
        df = df.sort_values(["player_name", "season_year"])

    # Create a sequential event index per player
    df["event_seq"] = df.groupby("player_name").cumcount()

    form_features = []

    for _, group in df.groupby("player_name"):
        if len(group) < 2:
            continue

        for idx, row in group.iterrows():
            event_seq = row["event_seq"]
            prior = group[group["event_seq"] < event_seq]

            if prior.empty:
                continue

            feat = {
                "player_name": row["player_name"],
                "tournament_name": row["tournament_name"],
                "season_year": row["season_year"],
                "events_played": len(prior),
            }

            if "date" in row.index and pd.notna(row["date"]):
                feat["date"] = row["date"]

            for w in windows:
                recent = prior.tail(w)
                n = len(recent)
                suffix = f"_{w}"

                feat[f"avg_finish{suffix}"] = recent["position_num"].mean() if n > 0 else None
                feat[f"top5_rate{suffix}"] = recent["top_5"].mean() if n > 0 else None
                feat[f"top10_rate{suffix}"] = recent["top_10"].mean() if n > 0 else None
                feat[f"cut_rate{suffix}"] = recent["made_cut"].mean() if n > 0 else None

                if "total_to_par" in recent.columns:
                    feat[f"avg_to_par{suffix}"] = recent["total_to_par"].mean() if n > 0 else None

            form_features.append(feat)

    result_df = pd.DataFrame(form_features)
    print(f"  [Features] Recent form: {len(result_df)} player-events, windows={windows}")
    return result_df


# ============================================================================
# 3. COURSE HISTORY
# ============================================================================

def build_course_history_features(results: pd.DataFrame) -> pd.DataFrame:
    """
    For each player-tournament, compute their historical performance at
    that same tournament (proxy for course fit).

    Only uses data from PRIOR years (not the current event).

    Features:
        - course_appearances   : Times played this tournament before
        - course_avg_finish    : Average finish at this tournament
        - course_best_finish   : Best finish at this tournament
        - course_top5_rate     : Top-5 rate at this tournament
        - course_cut_rate      : Cut rate at this tournament
        - course_avg_to_par    : Average score-to-par at this tournament
    """
    if results.empty:
        return pd.DataFrame()

    df = results.copy()
    df = df.sort_values(["player_name", "tournament_name", "season_year"])

    history_features = []

    for (player, tourn), group in df.groupby(["player_name", "tournament_name"]):
        for idx, row in group.iterrows():
            prior = group[group["season_year"] < row["season_year"]]

            feat = {
                "player_name": player,
                "tournament_name": tourn,
                "season_year": row["season_year"],
                "course_appearances": len(prior),
            }

            if len(prior) > 0:
                feat["course_avg_finish"] = prior["position_num"].mean()
                feat["course_best_finish"] = prior["position_num"].min()
                feat["course_top5_rate"] = prior["top_5"].mean()
                feat["course_cut_rate"] = prior["made_cut"].mean()
                if "total_to_par" in prior.columns:
                    feat["course_avg_to_par"] = prior["total_to_par"].mean()

            history_features.append(feat)

    result_df = pd.DataFrame(history_features)
    print(f"  [Features] Course history: {len(result_df)} player-tournament entries")
    return result_df


# ============================================================================
# 4. FEDEX CUP POWER SCORE
# ============================================================================

def calculate_power_score(stats_wide: pd.DataFrame) -> pd.DataFrame:
    """
    FedEx Cup Power Score — a composite ranking that weights key
    performance metrics to create a single player strength indicator.

    Components (normalized 0-100, weighted):
        - Strokes Gained: Total     (30%)
        - Scoring Average           (20%)
        - Top-10 Rate               (15%)
        - SG: Approach              (10%)
        - SG: Putting               (10%)
        - Birdie Average            (10%)
        - FedEx Cup Points          (5%)

    Args:
        stats_wide: Wide-format stats DataFrame

    Returns:
        DataFrame with [player_name, year, power_score, power_rank, tier]
    """
    if stats_wide.empty:
        return pd.DataFrame()

    df = stats_wide.copy()

    # Define components and weights
    components = {
        "sg_total": 0.30,
        "scoring_avg": 0.20,
        "top_10_finishes": 0.15,
        "sg_approach": 0.10,
        "sg_putting": 0.10,
        "birdie_avg": 0.10,
        "fedex_cup_points": 0.05,
    }

    # For scoring average, lower is better — we'll invert it
    invert_cols = {"scoring_avg"}

    # Normalize each component to 0-100 within each year
    for year, year_group in df.groupby("year"):
        for col, weight in components.items():
            if col not in df.columns:
                continue

            values = year_group[col].dropna()
            if len(values) < 2:
                continue

            min_val, max_val = values.min(), values.max()
            if max_val == min_val:
                continue

            mask = (df["year"] == year) & df[col].notna()

            if col in invert_cols:
                # Lower is better: invert so best score gets 100
                df.loc[mask, f"norm_{col}"] = (
                    (max_val - df.loc[mask, col]) / (max_val - min_val) * 100
                )
            else:
                # Higher is better
                df.loc[mask, f"norm_{col}"] = (
                    (df.loc[mask, col] - min_val) / (max_val - min_val) * 100
                )

    # Calculate weighted power score
    df["power_score"] = 0.0
    total_weight_applied = 0.0

    for col, weight in components.items():
        norm_col = f"norm_{col}"
        if norm_col in df.columns:
            df["power_score"] += df[norm_col].fillna(0) * weight
            total_weight_applied += weight

    # Rescale if not all components were available
    if total_weight_applied > 0 and total_weight_applied < 1.0:
        df["power_score"] = df["power_score"] / total_weight_applied

    # Rank within each year
    df["power_rank"] = df.groupby("year")["power_score"].rank(
        ascending=False, method="min"
    ).astype(int)

    # Assign tiers
    df["tier"] = pd.cut(
        df["power_rank"],
        bins=[0, 10, 30, 60, 125, float("inf")],
        labels=["Elite", "Contender", "Solid", "Fringe", "Field"],
    )

    result = df[["player_name", "year", "power_score", "power_rank", "tier"]].copy()
    result = result.sort_values(["year", "power_rank"])

    print(f"  [Power Score] Computed for {len(result)} player-seasons")
    return result


# ============================================================================
# 5. MASTER FEATURE BUILDER
# ============================================================================

def build_all_features(
    stats_wide: pd.DataFrame,
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Orchestrate all feature engineering and merge into a single
    model-ready dataset.

    Args:
        stats_wide: Wide-format player stats (player_name, year, stat_cols...)
        results: Tournament results (player_name, tournament_name, season_year, ...)

    Returns:
        Combined DataFrame with target variable (top_5) and all features
    """
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    # --- Target variable is already in results: 'top_5' ---

    # 1. Prior-season stats
    prior_stats = build_prior_season_features(stats_wide)

    # 2. Recent form
    form = build_recent_form_features(results)

    # 3. Course history
    course = build_course_history_features(results)

    # 4. Power score (also shifted forward for prediction)
    power = calculate_power_score(stats_wide)
    if not power.empty:
        power["predict_year"] = power["year"] + 1
        power = power.drop(columns=["year"])
        power = power.rename(columns={
            "power_score": "prev_power_score",
            "power_rank": "prev_power_rank",
            "tier": "prev_tier",
        })

    # --- Merge everything onto results ---
    print("\n  [Merge] Combining features...")

    df = results.copy()

    # Merge prior-season stats
    if not prior_stats.empty:
        df = df.merge(
            prior_stats,
            left_on=["player_name", "season_year"],
            right_on=["player_name", "predict_year"],
            how="left",
        )
        if "predict_year" in df.columns:
            df = df.drop(columns=["predict_year"])

    # Merge recent form
    if not form.empty:
        merge_cols = ["player_name", "tournament_name", "season_year"]
        form_merge = form.drop(columns=["date"], errors="ignore")
        df = df.merge(form_merge, on=merge_cols, how="left")

    # Merge course history
    if not course.empty:
        df = df.merge(
            course,
            on=["player_name", "tournament_name", "season_year"],
            how="left",
        )

    # Merge power score
    if not power.empty:
        df = df.merge(
            power,
            left_on=["player_name", "season_year"],
            right_on=["player_name", "predict_year"],
            how="left",
        )
        if "predict_year" in df.columns:
            df = df.drop(columns=["predict_year"])

    # Encode tier as numeric
    tier_map = {"Elite": 5, "Contender": 4, "Solid": 3, "Fringe": 2, "Field": 1}
    if "prev_tier" in df.columns:
        df["prev_tier_num"] = df["prev_tier"].map(tier_map)

    print(f"  [Merge] Final dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  [Merge] Top-5 positive rate: {df['top_5'].mean():.1%}")
    print(f"  [Merge] Players: {df['player_name'].nunique()}")
    print(f"  [Merge] Tournaments: {df['tournament_name'].nunique()}")

    return df


# ============================================================================
# FEATURE COLUMN LISTS (used by the model)
# ============================================================================

# Prior-season stat features
PRIOR_STAT_FEATURES = [
    "prev_sg_total", "prev_sg_tee_to_green", "prev_sg_off_the_tee",
    "prev_sg_approach", "prev_sg_around_the_green", "prev_sg_putting",
    "prev_driving_distance", "prev_driving_accuracy",
    "prev_greens_in_regulation", "prev_scrambling",
    "prev_putts_per_round", "prev_scoring_avg",
    "prev_birdie_avg", "prev_bogey_avoidance",
    "prev_top_10_finishes", "prev_cuts_made", "prev_fedex_cup_points",
]

# Recent form features
FORM_FEATURES = [
    "avg_finish_3", "avg_finish_5", "avg_finish_10",
    "top5_rate_3", "top5_rate_5", "top5_rate_10",
    "top10_rate_3", "top10_rate_5", "top10_rate_10",
    "cut_rate_5", "cut_rate_10",
    "avg_to_par_3", "avg_to_par_5", "avg_to_par_10",
    "events_played",
]

# Course history features
COURSE_FEATURES = [
    "course_appearances", "course_avg_finish", "course_best_finish",
    "course_top5_rate", "course_cut_rate", "course_avg_to_par",
]

# Power score features
POWER_FEATURES = [
    "prev_power_score", "prev_power_rank", "prev_tier_num",
]

# All features combined
ALL_FEATURES = PRIOR_STAT_FEATURES + FORM_FEATURES + COURSE_FEATURES + POWER_FEATURES

# Reduced feature set (for when data is sparse)
CORE_FEATURES = [
    "prev_sg_total", "prev_sg_putting", "prev_sg_approach",
    "prev_scoring_avg", "prev_top_10_finishes",
    "avg_finish_5", "top5_rate_5", "cut_rate_5", "avg_to_par_5",
    "course_appearances", "course_avg_finish",
    "prev_power_score", "prev_power_rank",
    "events_played",
]
