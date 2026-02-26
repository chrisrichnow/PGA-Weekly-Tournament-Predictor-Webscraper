"""
PGA Tour Top-5 Prediction Model — Weekly Predictions
======================================================
Generates Top-5 finish predictions for upcoming or any tournament.
Uses the trained model to score every player in the field and output
ranked predictions with confidence probabilities.

Usage:
    python predict.py                                  # Next tournament
    python predict.py --tournament "The Masters"       # Specific tournament
    python predict.py --top 20                         # Show top 20 picks
    python predict.py --output predictions.csv         # Save to CSV
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from model.train_model import load_model
from model.feature_engineering import CORE_FEATURES, ALL_FEATURES

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
PREDICTIONS_DIR = os.path.join(PROJECT_ROOT, "data", "predictions")
os.makedirs(PREDICTIONS_DIR, exist_ok=True)


# ============================================================================
# PREDICTION GENERATION
# ============================================================================

def generate_predictions(
    feature_df: pd.DataFrame,
    pipeline,
    feature_names: list[str],
    tournament_name: str = "",
    top_n: int = 30,
) -> pd.DataFrame:
    """
    Score each player and generate ranked Top-5 predictions.

    Args:
        feature_df: DataFrame with player features (must include player_name)
        pipeline: Trained sklearn pipeline
        feature_names: Feature column names the model expects
        tournament_name: Name for display/output
        top_n: Number of top picks to highlight

    Returns:
        DataFrame with predictions sorted by probability
    """
    # Filter to available features
    available = [f for f in feature_names if f in feature_df.columns]
    if not available:
        print("ERROR: No matching features found in data.")
        return pd.DataFrame()

    X = feature_df[available].copy()

    # Generate predictions
    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = pipeline.predict(X)

    # Build output
    result = pd.DataFrame({
        "player_name": feature_df["player_name"].values,
        "top5_probability": np.round(probabilities, 4),
        "predicted_top5": predictions.astype(bool),
    })

    # Add tournament context if available
    if "tournament_name" in feature_df.columns:
        result["tournament"] = feature_df["tournament_name"].values
    elif tournament_name:
        result["tournament"] = tournament_name

    # Rank by probability
    result = result.sort_values("top5_probability", ascending=False).reset_index(drop=True)
    result["prediction_rank"] = range(1, len(result) + 1)

    # Confidence tier
    result["confidence"] = pd.cut(
        result["top5_probability"],
        bins=[0, 0.05, 0.10, 0.20, 0.35, 1.0],
        labels=["Low", "Below Avg", "Average", "Above Avg", "High"],
    )

    return result


def print_predictions(predictions: pd.DataFrame, top_n: int = 20):
    """Pretty-print the prediction results."""
    tournament = predictions["tournament"].iloc[0] if "tournament" in predictions.columns else "Tournament"

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print(f"║  TOP-5 PREDICTIONS: {tournament:38s}  ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  {'#':>3s}  {'Player':<30s}  {'Prob':>7s}  {'Confidence':<12s}")
    print(f"  {'─'*3}  {'─'*30}  {'─'*7}  {'─'*12}")

    for _, row in predictions.head(top_n).iterrows():
        rank = row["prediction_rank"]
        name = row["player_name"][:30]
        prob = row["top5_probability"]
        conf = row["confidence"]

        # Highlight top 5 picks
        marker = " ★" if rank <= 5 else "  "
        print(f"  {rank:3d}  {name:<30s}  {prob:6.1%}  {conf:<12s}{marker}")

    total_predicted = predictions["predicted_top5"].sum()
    print(f"\n  Field size: {len(predictions)}")
    print(f"  Predicted Top-5 finishers: {total_predicted}")
    print(f"  Average Top-5 probability: {predictions['top5_probability'].mean():.1%}")
    print(f"  Max probability: {predictions['top5_probability'].max():.1%}")


def save_predictions(predictions: pd.DataFrame, filename: str = None):
    """Save predictions to CSV."""
    if filename is None:
        tournament = predictions.get("tournament", pd.Series(["unknown"])).iloc[0]
        slug = tournament.lower().replace(" ", "_").replace(".", "")[:30]
        timestamp = datetime.now().strftime("%Y%m%d")
        filename = f"predictions_{slug}_{timestamp}.csv"

    filepath = os.path.join(PREDICTIONS_DIR, filename)
    predictions.to_csv(filepath, index=False)
    print(f"\n  Predictions saved: {filepath}")
    return filepath


# ============================================================================
# PREDICT FOR A SPECIFIC TOURNAMENT FROM THE DATASET
# ============================================================================

def predict_tournament(
    data_path: str = None,
    tournament_name: str = None,
    season_year: int = None,
    top_n: int = 20,
    save: bool = True,
) -> pd.DataFrame:
    """
    Generate predictions for a specific tournament in the dataset.

    If no tournament is specified, uses the most recent tournament
    in the dataset.
    """
    # Load model
    pipeline, feature_names = load_model()
    if pipeline is None:
        return pd.DataFrame()

    # Load feature data
    if data_path is None:
        candidates = [f for f in os.listdir(PROCESSED_DIR) if f.startswith("model_features_")]
        if not candidates:
            print("ERROR: No feature dataset found.")
            return pd.DataFrame()
        data_path = os.path.join(PROCESSED_DIR, sorted(candidates)[-1])

    df = pd.read_csv(data_path)

    # Filter to specific tournament
    if tournament_name:
        # Fuzzy match tournament name
        mask = df["tournament_name"].str.contains(tournament_name, case=False, na=False)
        if season_year:
            mask &= df["season_year"] == season_year
        df_tournament = df[mask]
    elif season_year:
        df_tournament = df[df["season_year"] == season_year]
        # Get the last tournament of that year
        if "date" in df_tournament.columns:
            last_date = df_tournament["date"].max()
            df_tournament = df_tournament[df_tournament["date"] == last_date]
    else:
        # Most recent tournament
        if "date" in df.columns:
            last_date = df["date"].max()
            df_tournament = df[df["date"] == last_date]
        else:
            last_year = df["season_year"].max()
            df_tournament = df[df["season_year"] == last_year]

    if df_tournament.empty:
        print(f"ERROR: No data found for tournament filter.")
        return pd.DataFrame()

    t_name = df_tournament["tournament_name"].iloc[0] if "tournament_name" in df_tournament.columns else "Unknown"
    print(f"  Generating predictions for: {t_name}")
    print(f"  Field size: {len(df_tournament)}")

    # Generate predictions
    predictions = generate_predictions(
        df_tournament, pipeline, feature_names,
        tournament_name=t_name, top_n=top_n,
    )

    # Add actual results if available (for backtesting)
    if "top_5" in df_tournament.columns:
        predictions = predictions.merge(
            df_tournament[["player_name", "tournament_name", "position", "position_num", "top_5"]].rename(
                columns={"top_5": "actual_top5", "position": "actual_position", "position_num": "actual_position_num"}
            ),
            on=["player_name"],
            how="left",
            suffixes=("", "_actual"),
        )

    print_predictions(predictions, top_n=top_n)

    # Backtesting accuracy if actuals are available
    if "actual_top5" in predictions.columns:
        print(f"\n  BACKTEST RESULTS:")
        for n in [5, 10, 20]:
            if len(predictions) >= n:
                top_picks = predictions.head(n)
                hits = top_picks["actual_top5"].sum()
                print(f"    Top {n:2d} picks: {hits}/{n} actual Top-5 ({hits/n:.0%})")

    if save:
        save_predictions(predictions)

    return predictions


# ============================================================================
# BATCH BACKTEST
# ============================================================================

def backtest_all_tournaments(
    data_path: str = None,
    season_year: int = None,
) -> pd.DataFrame:
    """
    Run predictions on every tournament in a season and evaluate accuracy.
    """
    pipeline, feature_names = load_model()
    if pipeline is None:
        return pd.DataFrame()

    if data_path is None:
        candidates = [f for f in os.listdir(PROCESSED_DIR) if f.startswith("model_features_")]
        if not candidates:
            return pd.DataFrame()
        data_path = os.path.join(PROCESSED_DIR, sorted(candidates)[-1])

    df = pd.read_csv(data_path)

    if season_year:
        df = df[df["season_year"] == season_year]

    if df.empty:
        return pd.DataFrame()

    print(f"\n  Backtesting {df['tournament_name'].nunique()} tournaments in {season_year or 'all years'}...")

    all_results = []

    for tourn_name, tourn_group in df.groupby("tournament_name"):
        if len(tourn_group) < 10:
            continue

        preds = generate_predictions(tourn_group, pipeline, feature_names, tourn_name)

        if "top_5" in tourn_group.columns:
            preds = preds.merge(
                tourn_group[["player_name", "top_5"]].rename(columns={"top_5": "actual_top5"}),
                on="player_name", how="left",
            )
            preds["tournament"] = tourn_name

            all_results.append(preds)

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)

    # Aggregate accuracy
    print(f"\n  {'='*55}")
    print(f"  BACKTEST SUMMARY ({combined['tournament'].nunique()} tournaments)")
    print(f"  {'='*55}")

    for n in [5, 10, 20]:
        top_picks = combined.groupby("tournament").apply(
            lambda g: g.head(n)["actual_top5"].sum()
        )
        avg_hits = top_picks.mean()
        print(f"    Top {n:2d} picks: avg {avg_hits:.1f} hits per tournament ({avg_hits/n:.0%})")

    save_predictions(combined, f"backtest_{season_year or 'all'}.csv")
    return combined


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate PGA Tour Top-5 Predictions")
    parser.add_argument("--tournament", type=str, default=None, help="Tournament name to predict")
    parser.add_argument("--year", type=int, default=None, help="Season year")
    parser.add_argument("--top", type=int, default=20, help="Number of top picks to show")
    parser.add_argument("--data", type=str, default=None, help="Path to feature dataset")
    parser.add_argument("--backtest", action="store_true", help="Run backtest on full season")
    parser.add_argument("--no-save", action="store_true", help="Don't save predictions to file")

    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║     PGA TOUR TOP-5 PREDICTIONS — WEEKLY FORECAST        ║")
    print("╚══════════════════════════════════════════════════════════╝")

    if args.backtest:
        backtest_all_tournaments(data_path=args.data, season_year=args.year)
    else:
        predict_tournament(
            data_path=args.data,
            tournament_name=args.tournament,
            season_year=args.year,
            top_n=args.top,
            save=not args.no_save,
        )


if __name__ == "__main__":
    main()
