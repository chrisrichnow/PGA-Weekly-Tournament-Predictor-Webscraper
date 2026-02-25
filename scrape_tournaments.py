"""
PGA Tour Web Scraper - Tournament Results & Leaderboards
==========================================================
Scrapes historical tournament results from ESPN's golf API (publicly
available JSON endpoints) and supplements with pgatour.com data.

ESPN provides clean JSON leaderboard data that's more reliable for
programmatic access than pgatour.com's JS-rendered pages.

Usage:
    python scrape_tournaments.py                        # Current season
    python scrape_tournaments.py --start-year 2015      # From 2015 to present
    python scrape_tournaments.py --majors-only          # Only major championships
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Optional

import pandas as pd
from bs4 import BeautifulSoup

from config import (
    ESPN_LEADERBOARD_URL,
    ESPN_SCHEDULE_URL,
    DEFAULT_START_YEAR,
    DEFAULT_END_YEAR,
    MAJOR_TOURNAMENTS,
    RAW_DIR,
)
from utils import (
    logger,
    fetch_url,
    fetch_json,
    save_csv,
    clean_player_name,
    parse_number,
    parse_position,
    progress_bar,
)


# ============================================================================
# ESPN API — TOURNAMENT SCHEDULE
# ============================================================================

def get_espn_schedule(year: int) -> list[dict]:
    """
    Fetch the PGA Tour tournament schedule for a given year from ESPN's API.

    Returns a list of tournament dictionaries with:
        - id: ESPN tournament ID
        - name: Tournament name
        - start_date: Start date string
        - end_date: End date string
        - course: Course name (if available)
        - is_major: Whether it's a major championship
    """
    url = f"https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard"
    params = {"dates": str(year)}

    data = fetch_json(url, params=params)
    if data is None:
        logger.warning(f"Could not fetch ESPN schedule for {year}")
        return []

    tournaments = []
    events = data.get("events", [])

    for event in events:
        tournament = {
            "id": event.get("id", ""),
            "name": event.get("name", ""),
            "short_name": event.get("shortName", ""),
            "start_date": event.get("date", ""),
            "end_date": event.get("endDate", ""),
            "season_year": year,
            "is_major": _is_major(event.get("name", "")),
        }

        # Extract course info from competitions
        competitions = event.get("competitions", [])
        if competitions:
            comp = competitions[0]
            venue = comp.get("venue", {})
            tournament["course"] = venue.get("fullName", "")
            tournament["city"] = venue.get("address", {}).get("city", "")
            tournament["state"] = venue.get("address", {}).get("state", "")
            tournament["country"] = venue.get("address", {}).get("country", "")
            tournament["purse"] = comp.get("purse", None)

        tournaments.append(tournament)

    logger.info(f"Found {len(tournaments)} tournaments for {year}")
    return tournaments


def _is_major(tournament_name: str) -> bool:
    """Check if a tournament is a major championship."""
    major_keywords = [
        "masters", "pga championship", "u.s. open", "us open",
        "the open", "british open", "open championship"
    ]
    name_lower = tournament_name.lower()
    return any(kw in name_lower for kw in major_keywords)


# ============================================================================
# ESPN API — LEADERBOARD / RESULTS
# ============================================================================

def scrape_espn_leaderboard(tournament_id: str, tournament_name: str = "") -> pd.DataFrame:
    """
    Scrape a tournament leaderboard from ESPN's API.

    ESPN provides leaderboard data as JSON through their public API,
    which is much cleaner than scraping rendered HTML.

    Args:
        tournament_id: ESPN tournament/event ID
        tournament_name: Name for logging/identification

    Returns:
        DataFrame with columns:
            player_name, position, position_num, total_score, total_to_par,
            rounds (r1-r4), tournament_id, tournament_name
    """
    url = f"https://site.api.espn.com/apis/site/v2/sports/golf/pga/leaderboard"
    params = {"event": tournament_id}

    data = fetch_json(url, params=params)
    if data is None:
        # Fallback: try the scoreboard endpoint
        url = f"https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard"
        params = {"event": tournament_id}
        data = fetch_json(url, params=params)

    if data is None:
        logger.warning(f"Could not fetch leaderboard for {tournament_name} ({tournament_id})")
        return pd.DataFrame()

    return _parse_espn_leaderboard_json(data, tournament_id, tournament_name)


def _parse_espn_leaderboard_json(data: dict, tournament_id: str, tournament_name: str) -> pd.DataFrame:
    """Parse ESPN leaderboard JSON response into a DataFrame."""
    rows = []

    events = data.get("events", [data]) if "events" in data else [data]

    for event in events:
        event_name = event.get("name", tournament_name)
        event_date = event.get("date", "")

        competitions = event.get("competitions", [])
        for comp in competitions:
            competitors = comp.get("competitors", [])

            for player in competitors:
                # Basic info
                athlete = player.get("athlete", {})
                player_name = athlete.get("displayName", "")
                if not player_name:
                    player_name = f"{athlete.get('firstName', '')} {athlete.get('lastName', '')}".strip()

                status = player.get("status", {})
                position_str = status.get("position", {}).get("displayName", "")
                if not position_str:
                    position_str = str(player.get("sortOrder", ""))

                # Score info
                score_data = player.get("score", {})
                total_to_par = None
                total_score = None

                # Try different score fields
                if isinstance(score_data, dict):
                    total_to_par = score_data.get("displayValue", None)
                elif isinstance(score_data, (int, float)):
                    total_to_par = score_data

                # Statistics / line scores (round-by-round)
                round_scores = {}
                linescores = player.get("linescores", [])
                for i, ls in enumerate(linescores[:4], 1):
                    val = ls.get("displayValue", ls.get("value", None))
                    round_scores[f"r{i}"] = parse_number(str(val), as_type=int) if val else None

                # Calculate total
                round_values = [v for v in round_scores.values() if v is not None]
                if round_values:
                    total_score = sum(round_values)

                row = {
                    "player_name": clean_player_name(player_name),
                    "position": position_str,
                    "position_num": parse_position(position_str),
                    "total_score": total_score,
                    "total_to_par": parse_number(str(total_to_par)) if total_to_par else None,
                    "r1": round_scores.get("r1"),
                    "r2": round_scores.get("r2"),
                    "r3": round_scores.get("r3"),
                    "r4": round_scores.get("r4"),
                    "tournament_id": tournament_id,
                    "tournament_name": event_name,
                    "date": event_date,
                    "made_cut": position_str not in ("CUT", "MC", "WD", "DQ"),
                    "top_5": (parse_position(position_str) or 999) <= 5,
                    "top_10": (parse_position(position_str) or 999) <= 10,
                    "win": (parse_position(position_str) or 999) == 1,
                }
                rows.append(row)

    df = pd.DataFrame(rows)

    if not df.empty:
        # Sort by position
        df = df.sort_values("position_num", na_position="last").reset_index(drop=True)
        logger.info(f"  Parsed {len(df)} players for {tournament_name}")

    return df


# ============================================================================
# BATCH SCRAPING — FULL SEASON RESULTS
# ============================================================================

def scrape_season_results(
    year: int,
    majors_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Scrape all tournament results for a season.

    Returns:
        (schedule_df, results_df)
            schedule_df: Tournament schedule/metadata
            results_df: Combined leaderboard for all events
    """
    logger.info(f"Scraping {year} season {'(majors only)' if majors_only else ''}")

    # Get schedule
    tournaments = get_espn_schedule(year)
    if not tournaments:
        return pd.DataFrame(), pd.DataFrame()

    schedule_df = pd.DataFrame(tournaments)

    if majors_only:
        tournaments = [t for t in tournaments if t["is_major"]]
        logger.info(f"  Filtered to {len(tournaments)} major championships")

    # Scrape each tournament's leaderboard
    all_results = []
    for i, t in enumerate(tournaments, 1):
        progress_bar(i, len(tournaments), prefix=f"  {year}")
        result = scrape_espn_leaderboard(t["id"], t["name"])
        if not result.empty:
            result["season_year"] = year
            result["is_major"] = t["is_major"]
            result["course"] = t.get("course", "")
            all_results.append(result)

    print()  # newline after progress bar

    results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    return schedule_df, results_df


def scrape_multi_season_results(
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    majors_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Scrape tournament results across multiple seasons.

    Returns:
        (all_schedules, all_results) — combined DataFrames
    """
    all_schedules = []
    all_results = []

    for year in range(start_year, end_year + 1):
        schedule_df, results_df = scrape_season_results(year, majors_only=majors_only)
        if not schedule_df.empty:
            all_schedules.append(schedule_df)
        if not results_df.empty:
            all_results.append(results_df)

    combined_schedule = pd.concat(all_schedules, ignore_index=True) if all_schedules else pd.DataFrame()
    combined_results = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()

    return combined_schedule, combined_results


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Scrape PGA Tour tournament results")
    parser.add_argument(
        "--start-year", type=int, default=DEFAULT_START_YEAR,
        help=f"First season year (default: {DEFAULT_START_YEAR})"
    )
    parser.add_argument(
        "--end-year", type=int, default=DEFAULT_END_YEAR,
        help=f"Last season year (default: {DEFAULT_END_YEAR})"
    )
    parser.add_argument(
        "--majors-only", action="store_true",
        help="Only scrape major championships"
    )
    parser.add_argument(
        "--output-prefix", type=str, default="pga_tournaments",
        help="Prefix for output filenames"
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("PGA TOUR TOURNAMENT RESULTS SCRAPER")
    logger.info(f"Years: {args.start_year}-{args.end_year}")
    logger.info(f"Majors only: {args.majors_only}")
    logger.info("=" * 60)

    schedule_df, results_df = scrape_multi_season_results(
        start_year=args.start_year,
        end_year=args.end_year,
        majors_only=args.majors_only,
    )

    # Save schedule
    if not schedule_df.empty:
        sched_file = f"{args.output_prefix}_schedule_{args.start_year}_{args.end_year}.csv"
        save_csv(schedule_df, sched_file)
        print(f"\n✓ Schedule saved: data/processed/{sched_file}")

    # Save results
    if not results_df.empty:
        results_file = f"{args.output_prefix}_results_{args.start_year}_{args.end_year}.csv"
        save_csv(results_df, results_file)
        print(f"✓ Results saved: data/processed/{results_file}")

        # Print summary
        print(f"\n{'='*50}")
        print(f"SUMMARY")
        print(f"{'='*50}")
        print(f"Tournaments:  {results_df['tournament_name'].nunique()}")
        print(f"Players:      {results_df['player_name'].nunique()}")
        print(f"Total rows:   {len(results_df)}")
        if "top_5" in results_df.columns:
            print(f"Top 5s:       {results_df['top_5'].sum()}")
    else:
        logger.warning("No results collected.")


if __name__ == "__main__":
    main()
