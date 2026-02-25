"""
PGA Tour Web Scraper - Course & Tournament Field Info
======================================================
Scrapes course details (par, yardage, location) and tournament field
(player entries) from ESPN and pgatour.com.

Useful for the prediction model to incorporate course-specific features.

Usage:
    python scrape_courses.py                       # All courses from schedule
    python scrape_courses.py --year 2024           # Specific year
    python scrape_courses.py --tournament masters   # Specific tournament
"""

import argparse
import json
import os
import re
import sys

import pandas as pd
from bs4 import BeautifulSoup

from config import (
    DEFAULT_START_YEAR,
    DEFAULT_END_YEAR,
    MAJOR_TOURNAMENTS,
)
from utils import (
    logger,
    fetch_url,
    fetch_json,
    save_csv,
    clean_player_name,
    parse_number,
    progress_bar,
)


# ============================================================================
# COURSE INFORMATION
# ============================================================================

def scrape_course_info_from_espn(tournament_id: str) -> dict:
    """
    Extract course information from an ESPN event page.

    Returns dict with: course_name, par, yardage, city, state, country
    """
    url = f"https://site.api.espn.com/apis/site/v2/sports/golf/pga/leaderboard"
    params = {"event": tournament_id}
    data = fetch_json(url, params=params)

    if data is None:
        return {}

    course_info = {
        "tournament_id": tournament_id,
        "course_name": "",
        "par": None,
        "yardage": None,
        "city": "",
        "state": "",
        "country": "",
    }

    events = data.get("events", [data]) if "events" in data else [data]
    for event in events:
        course_info["tournament_name"] = event.get("name", "")

        courses = event.get("courses", [])
        for c in courses:
            course_info["course_name"] = c.get("name", "")
            course_info["par"] = c.get("par", None)
            course_info["yardage"] = c.get("yardage", None)

            address = c.get("address", {})
            course_info["city"] = address.get("city", "")
            course_info["state"] = address.get("state", "")
            course_info["country"] = address.get("country", "")

        # Also check competitions → venue
        comps = event.get("competitions", [])
        for comp in comps:
            venue = comp.get("venue", {})
            if venue:
                if not course_info["course_name"]:
                    course_info["course_name"] = venue.get("fullName", "")
                address = venue.get("address", {})
                if not course_info["city"]:
                    course_info["city"] = address.get("city", "")
                if not course_info["state"]:
                    course_info["state"] = address.get("state", "")

    return course_info


def scrape_all_courses(start_year: int, end_year: int) -> pd.DataFrame:
    """
    Scrape course info for all tournaments across multiple seasons.

    Uses the tournament schedule from ESPN to identify events, then
    fetches course details for each.
    """
    from scrape_tournaments import get_espn_schedule

    all_courses = []
    seen_tournaments = set()

    for year in range(start_year, end_year + 1):
        logger.info(f"Fetching course info for {year} season...")
        tournaments = get_espn_schedule(year)

        for i, t in enumerate(tournaments, 1):
            progress_bar(i, len(tournaments), prefix=f"  {year} courses")

            # Skip duplicates (same tournament across years at same course)
            tid = t["id"]
            if tid in seen_tournaments:
                continue
            seen_tournaments.add(tid)

            info = scrape_course_info_from_espn(tid)
            if info:
                info["season_year"] = year
                info["is_major"] = t.get("is_major", False)
                all_courses.append(info)

        print()  # newline after progress bar

    df = pd.DataFrame(all_courses)
    if not df.empty:
        logger.info(f"Collected info for {len(df)} tournament-courses")
    return df


# ============================================================================
# TOURNAMENT FIELD (Player entries for a specific event)
# ============================================================================

def scrape_tournament_field(tournament_id: str, tournament_name: str = "") -> pd.DataFrame:
    """
    Get the list of players entered in a tournament.

    This pulls from the leaderboard data — so it works for completed
    events (all players listed) and upcoming events (field list).

    Returns DataFrame with: player_name, player_id, country, amateur
    """
    url = f"https://site.api.espn.com/apis/site/v2/sports/golf/pga/leaderboard"
    params = {"event": tournament_id}
    data = fetch_json(url, params=params)

    if data is None:
        return pd.DataFrame()

    players = []
    events = data.get("events", [data]) if "events" in data else [data]

    for event in events:
        comps = event.get("competitions", [])
        for comp in comps:
            for competitor in comp.get("competitors", []):
                athlete = competitor.get("athlete", {})
                flag = athlete.get("flag", {})

                player = {
                    "player_name": clean_player_name(athlete.get("displayName", "")),
                    "espn_player_id": athlete.get("id", ""),
                    "country": flag.get("alt", ""),
                    "country_code": flag.get("href", "").split("/")[-1].replace(".png", "") if flag.get("href") else "",
                    "amateur": athlete.get("amateur", False),
                    "tournament_id": tournament_id,
                    "tournament_name": tournament_name or event.get("name", ""),
                }
                players.append(player)

    df = pd.DataFrame(players)
    if not df.empty:
        logger.info(f"  Field: {len(df)} players for {tournament_name}")
    return df


def scrape_major_fields(start_year: int, end_year: int) -> pd.DataFrame:
    """
    Scrape player fields for major championships across multiple years.
    Useful for tracking who plays in majors for the prediction model.
    """
    from scrape_tournaments import get_espn_schedule

    all_fields = []

    for year in range(start_year, end_year + 1):
        logger.info(f"Getting major fields for {year}...")
        tournaments = get_espn_schedule(year)
        majors = [t for t in tournaments if t["is_major"]]

        for t in majors:
            field = scrape_tournament_field(t["id"], t["name"])
            if not field.empty:
                field["season_year"] = year
                field["is_major"] = True
                all_fields.append(field)

    if all_fields:
        combined = pd.concat(all_fields, ignore_index=True)
        logger.info(f"Total major field entries: {len(combined)}")
        return combined
    return pd.DataFrame()


# ============================================================================
# COURSE HISTORY — Player performance at specific courses
# ============================================================================

def build_course_history(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    From a results DataFrame, compute each player's historical performance
    at each course. This is a derived feature rather than scraped directly.

    Args:
        results_df: DataFrame from scrape_tournaments with columns:
                    player_name, tournament_name, course, position_num,
                    total_to_par, season_year

    Returns:
        DataFrame with per-player-per-course aggregated stats:
            - appearances, avg_finish, best_finish, avg_to_par,
              top_5_rate, cut_rate
    """
    if results_df.empty:
        return pd.DataFrame()

    # Group by player and tournament (course proxy)
    grouped = results_df.groupby(["player_name", "tournament_name"])

    history = grouped.agg(
        appearances=("position_num", "count"),
        avg_finish=("position_num", "mean"),
        best_finish=("position_num", "min"),
        avg_to_par=("total_to_par", "mean"),
        top_5_count=("top_5", "sum"),
        made_cut_count=("made_cut", "sum"),
    ).reset_index()

    history["top_5_rate"] = history["top_5_count"] / history["appearances"]
    history["cut_rate"] = history["made_cut_count"] / history["appearances"]

    # Get course name if available
    if "course" in results_df.columns:
        course_map = (
            results_df.groupby("tournament_name")["course"]
            .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "")
            .to_dict()
        )
        history["course"] = history["tournament_name"].map(course_map)

    logger.info(f"Built course history: {len(history)} player-course combinations")
    return history


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Scrape PGA Tour course & field info")
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument(
        "--mode",
        choices=["courses", "fields", "both"],
        default="both",
        help="What to scrape (default: both)",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("PGA TOUR COURSE & FIELD SCRAPER")
    logger.info(f"Years: {args.start_year}-{args.end_year}")
    logger.info("=" * 60)

    if args.mode in ("courses", "both"):
        courses_df = scrape_all_courses(args.start_year, args.end_year)
        if not courses_df.empty:
            fname = f"pga_courses_{args.start_year}_{args.end_year}.csv"
            save_csv(courses_df, fname)
            print(f"\n✓ Course info saved: data/processed/{fname}")

    if args.mode in ("fields", "both"):
        fields_df = scrape_major_fields(args.start_year, args.end_year)
        if not fields_df.empty:
            fname = f"pga_major_fields_{args.start_year}_{args.end_year}.csv"
            save_csv(fields_df, fname)
            print(f"✓ Major fields saved: data/processed/{fname}")


if __name__ == "__main__":
    main()
