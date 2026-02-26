"""
PGA Tour Top-5 Prediction Model — Feature Builder
====================================================
Bridges the scraper and the model: loads scraped CSV data, runs feature
engineering, and outputs a model-ready dataset.

This is the glue between:
    scraper/ (data collection)  →  model/ (prediction)

Usage:
    python build_features.py                          # Auto-detect files
    python build_features.py --stats-file stats.csv   # Specify files
"""

import argparse
import glob
import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from model.feature_engineering import (
    build_all_features,
    calculate_power_score,
    build_prior_season_features,
)

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


def find_latest_file(pattern: str) -> str | None:
    """Find the most recently modified file matching a glob pattern."""
    matches = glob.glob(os.path.join(PROCESSED_DIR, pattern))
    if matches:
        return max(matches, key=os.path.getmtime)
    return None


def load_stats(filepath: str = None) -> pd.DataFrame:
    """Load player stats in wide format."""
    if filepath is None:
        filepath = find_latest_file("player_stats_wide_*.csv")
    if filepath is None:
        filepath = find_latest_file("*stats*wide*.csv")

    if filepath is None:
        print("  WARNING: No player stats file found.")
        return pd.DataFrame()

    print(f"  Loading stats: {os.path.basename(filepath)}")
    df = pd.read_csv(filepath)
    print(f"    {len(df)} player-seasons, {len(df.columns)} columns")
    return df


def load_results(filepath: str = None) -> pd.DataFrame:
    """Load tournament results."""
    if filepath is None:
        filepath = find_latest_file("tournament_results_*.csv")
    if filepath is None:
        filepath = find_latest_file("*results*.csv")

    if filepath is None:
        print("  WARNING: No tournament results file found.")
        return pd.DataFrame()

    print(f"  Loading results: {os.path.basename(filepath)}")
    df = pd.read_csv(filepath)
    print(f"    {len(df)} player-tournament rows")

    # Ensure required columns exist
    required = ["player_name", "tournament_name", "season_year", "top_5", "made_cut"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"  ERROR: Missing required columns: {missing}")
        return pd.DataFrame()

    # Ensure boolean columns
    for col in ["top_5", "top_10", "made_cut", "win"]:
        if col in df.columns:
            df[col] = df[col].astype(bool)

    return df


def main():
    parser = argparse.ArgumentParser(description="Build model features from scraped data")
    parser.add_argument("--stats-file", type=str, default=None, help="Path to stats CSV (wide format)")
    parser.add_argument("--results-file", type=str, default=None, help="Path to results CSV")
    parser.add_argument("--output", type=str, default=None, help="Output filename")

    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║          PGA TOUR — FEATURE ENGINEERING                  ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print("Loading data...")

    stats = load_stats(args.stats_file)
    results = load_results(args.results_file)

    if results.empty:
        print("\nERROR: Tournament results are required. Run the scraper first:")
        print("  cd scraper && python run_pipeline.py")
        sys.exit(1)

    # Build features
    features_df = build_all_features(stats, results)

    if features_df.empty:
        print("\nERROR: Feature engineering produced no output.")
        sys.exit(1)

    # Save
    if args.output:
        output_name = args.output
    else:
        years = f"{features_df['season_year'].min()}_{features_df['season_year'].max()}"
        output_name = f"model_features_{years}.csv"

    output_path = os.path.join(PROCESSED_DIR, output_name)
    features_df.to_csv(output_path, index=False)

    print(f"\n✓ Feature dataset saved: {output_path}")
    print(f"  Shape: {features_df.shape[0]} rows × {features_df.shape[1]} columns")

    # Also save power scores separately (useful standalone)
    if not stats.empty:
        print("\nGenerating standalone Power Score rankings...")
        power = calculate_power_score(stats)
        if not power.empty:
            power_path = os.path.join(PROCESSED_DIR, f"power_scores_{years}.csv")
            power.to_csv(power_path, index=False)
            print(f"✓ Power scores saved: {power_path}")

            # Print top 10 for latest year
            latest = power[power["year"] == power["year"].max()].head(10)
            print(f"\n  Top 10 Power Rankings ({latest['year'].iloc[0]}):")
            print(f"  {'#':>3s}  {'Player':<30s}  {'Score':>6s}  {'Tier':<12s}")
            print(f"  {'─'*3}  {'─'*30}  {'─'*6}  {'─'*12}")
            for _, row in latest.iterrows():
                print(f"  {int(row['power_rank']):3d}  {row['player_name']:<30s}  {row['power_score']:6.1f}  {row['tier']}")


if __name__ == "__main__":
    main()
