"""
PGA Tour Web Scraper - Master Pipeline
========================================
Orchestrates all scraping modules to build a complete dataset for the
PGA Tour Top-5 Prediction Model. Runs stats, tournaments, and course
scrapers in sequence and merges the results.

Usage:
    python run_pipeline.py                     # Full pipeline, defaults
    python run_pipeline.py --quick             # Model stats only, last 3 years
    python run_pipeline.py --majors-only       # Major championships only
    python run_pipeline.py --start-year 2010   # Custom date range
"""

import argparse
import os
import sys
import time
from datetime import datetime

import pandas as pd

from config import (
    STAT_IDS,
    PREDICTION_MODEL_STATS,
    DEFAULT_START_YEAR,
    DEFAULT_END_YEAR,
    CURRENT_YEAR,
    PROCESSED_DIR,
)
from utils import logger, save_csv


def run_pipeline(
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    majors_only: bool = False,
    quick: bool = False,
    skip_stats: bool = False,
    skip_tournaments: bool = False,
    skip_courses: bool = False,
):
    """
    Run the full scraping pipeline.

    Steps:
        1. Scrape player statistics (SG, driving, putting, scoring, etc.)
        2. Scrape tournament results & leaderboards
        3. Scrape course/field information
        4. Merge into a unified dataset
        5. Engineer features for the prediction model
    """
    start_time = time.time()

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║           PGA TOUR DATA SCRAPING PIPELINE               ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  Years:        {start_year} → {end_year}")
    print(f"  Majors only:  {majors_only}")
    print(f"  Quick mode:   {quick}")
    print(f"  Output dir:   {PROCESSED_DIR}")
    print()

    stats_df = pd.DataFrame()
    results_df = pd.DataFrame()
    courses_df = pd.DataFrame()

    # ── Step 1: Player Statistics ─────────────────────────────────────
    if not skip_stats:
        print("━" * 60)
        print("STEP 1/4: Scraping Player Statistics")
        print("━" * 60)

        from scrape_stats import scrape_multiple_stats, pivot_stats_wide

        stat_names = PREDICTION_MODEL_STATS if quick else PREDICTION_MODEL_STATS

        stats_df = scrape_multiple_stats(
            stat_names=stat_names,
            start_year=start_year,
            end_year=end_year,
        )

        if not stats_df.empty:
            save_csv(stats_df, f"player_stats_long_{start_year}_{end_year}.csv")
            stats_wide = pivot_stats_wide(stats_df)
            save_csv(stats_wide, f"player_stats_wide_{start_year}_{end_year}.csv")
            print(f"  ✓ {len(stats_df)} stat records ({stats_df['player_name'].nunique()} players)")
        print()

    # ── Step 2: Tournament Results ────────────────────────────────────
    if not skip_tournaments:
        print("━" * 60)
        print("STEP 2/4: Scraping Tournament Results")
        print("━" * 60)

        from scrape_tournaments import scrape_multi_season_results

        schedule_df, results_df = scrape_multi_season_results(
            start_year=start_year,
            end_year=end_year,
            majors_only=majors_only,
        )

        if not schedule_df.empty:
            save_csv(schedule_df, f"tournament_schedule_{start_year}_{end_year}.csv")

        if not results_df.empty:
            save_csv(results_df, f"tournament_results_{start_year}_{end_year}.csv")
            print(f"  ✓ {len(results_df)} result rows ({results_df['tournament_name'].nunique()} tournaments)")
        print()

    # ── Step 3: Course & Field Info ───────────────────────────────────
    if not skip_courses:
        print("━" * 60)
        print("STEP 3/4: Scraping Course & Field Info")
        print("━" * 60)

        from scrape_courses import scrape_all_courses, build_course_history

        courses_df = scrape_all_courses(start_year, end_year)
        if not courses_df.empty:
            save_csv(courses_df, f"course_info_{start_year}_{end_year}.csv")
            print(f"  ✓ {len(courses_df)} course records")

        # Build course history from results
        if not results_df.empty:
            history_df = build_course_history(results_df)
            if not history_df.empty:
                save_csv(history_df, f"course_history_{start_year}_{end_year}.csv")
                print(f"  ✓ {len(history_df)} player-course history records")
        print()

    # ── Step 4: Merge & Feature Engineering ───────────────────────────
    print("━" * 60)
    print("STEP 4/4: Merging & Feature Engineering")
    print("━" * 60)

    model_df = _build_model_dataset(stats_df, results_df, courses_df)

    if not model_df.empty:
        save_csv(model_df, f"model_dataset_{start_year}_{end_year}.csv")
        print(f"  ✓ Model dataset: {model_df.shape[0]} rows × {model_df.shape[1]} columns")

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║                    PIPELINE COMPLETE                     ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  Elapsed time:  {elapsed / 60:.1f} minutes")
    print(f"  Output files:  {PROCESSED_DIR}/")
    print()

    # List output files
    if os.path.exists(PROCESSED_DIR):
        files = sorted(os.listdir(PROCESSED_DIR))
        for f in files:
            size = os.path.getsize(os.path.join(PROCESSED_DIR, f))
            print(f"    {f:50s} ({size / 1024:.0f} KB)")

    print()


def _build_model_dataset(
    stats_df: pd.DataFrame,
    results_df: pd.DataFrame,
    courses_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge stats, results, and course data into a single model-ready dataset.

    This creates temporal-safe features by only using stats from PRIOR seasons
    to predict tournament outcomes — preventing data leakage.
    """
    if stats_df.empty and results_df.empty:
        logger.warning("Insufficient data to build model dataset")
        return pd.DataFrame()

    # If we only have stats, return wide format
    if results_df.empty:
        from scrape_stats import pivot_stats_wide
        return pivot_stats_wide(stats_df)

    # If we have both stats and results, merge them
    if not stats_df.empty:
        # Pivot stats to wide format
        from scrape_stats import pivot_stats_wide
        stats_wide = pivot_stats_wide(stats_df)

        # TEMPORAL SAFETY: Use prior year's stats to predict current year
        # This prevents data leakage in the prediction model
        stats_wide["merge_year"] = stats_wide["year"] + 1  # shift forward

        # Merge results with prior-year stats
        model_df = results_df.merge(
            stats_wide,
            left_on=["player_name", "season_year"],
            right_on=["player_name", "merge_year"],
            how="left",
            suffixes=("", "_stat"),
        )

        # Drop helper columns
        if "merge_year" in model_df.columns:
            model_df = model_df.drop(columns=["merge_year"])
        if "year" in model_df.columns:
            model_df = model_df.drop(columns=["year"])

        logger.info(f"Merged dataset: {model_df.shape}")
        return model_df

    return results_df


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PGA Tour Data Scraping Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py                          Full pipeline, default years
  python run_pipeline.py --quick                  Quick run, last 3 years
  python run_pipeline.py --majors-only            Only major championships
  python run_pipeline.py --start-year 2010        Start from 2010
  python run_pipeline.py --skip-stats             Skip player stats (faster)
        """,
    )
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument("--majors-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Quick mode: 3 years, model stats only")
    parser.add_argument("--skip-stats", action="store_true")
    parser.add_argument("--skip-tournaments", action="store_true")
    parser.add_argument("--skip-courses", action="store_true")

    args = parser.parse_args()

    # Quick mode overrides
    if args.quick:
        args.start_year = max(args.start_year, CURRENT_YEAR - 3)

    run_pipeline(
        start_year=args.start_year,
        end_year=args.end_year,
        majors_only=args.majors_only,
        quick=args.quick,
        skip_stats=args.skip_stats,
        skip_tournaments=args.skip_tournaments,
        skip_courses=args.skip_courses,
    )


if __name__ == "__main__":
    main()
