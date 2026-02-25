"""
PGA Tour Web Scraper - Player Statistics
==========================================
Scrapes seasonal player statistics from pgatour.com/stats.
Targets key stats for the Top-5 prediction model including all
Strokes Gained categories, driving, approach, putting, and scoring.

Usage:
    python scrape_stats.py                           # All model stats, last 5 years
    python scrape_stats.py --start-year 2015         # From 2015 to present
    python scrape_stats.py --stats sg_total,scoring_avg  # Specific stats only
    python scrape_stats.py --all-stats               # Every mapped stat
"""

import argparse
import os
import re
import sys
import time

import pandas as pd
from bs4 import BeautifulSoup

from config import (
    STAT_IDS,
    PREDICTION_MODEL_STATS,
    STATS_URL_TEMPLATE,
    DEFAULT_START_YEAR,
    DEFAULT_END_YEAR,
    RAW_DIR,
)
from utils import (
    logger,
    fetch_url,
    save_csv,
    save_raw_html,
    load_raw_html,
    clean_player_name,
    parse_number,
    progress_bar,
)


# ============================================================================
# CORE SCRAPING FUNCTIONS
# ============================================================================

def build_stat_url(stat_id: str, year: int) -> str:
    """Build the pgatour.com stats page URL for a given stat and year."""
    return STATS_URL_TEMPLATE.format(stat_id=stat_id, year=year)


def scrape_stat_page(stat_name: str, stat_id: str, year: int, use_cache: bool = True) -> pd.DataFrame:
    """
    Scrape a single stat page from pgatour.com.

    The PGA Tour stats pages render data in HTML tables. This function
    fetches the page, parses the table, and returns a cleaned DataFrame.

    Args:
        stat_name: Human-readable stat name (e.g., "sg_total")
        stat_id: PGA Tour stat ID (e.g., "02675")
        year: Season year
        use_cache: If True, use cached HTML when available

    Returns:
        DataFrame with columns: [player_name, stat_value, rank, year, stat_name]
    """
    cache_file = f"stat_{stat_id}_{year}.html"
    url = build_stat_url(stat_id, year)

    # Try loading from cache first
    html_content = None
    if use_cache:
        html_content = load_raw_html(cache_file)
        if html_content:
            logger.debug(f"Using cached HTML for {stat_name} ({year})")

    # Fetch if not cached
    if html_content is None:
        response = fetch_url(url)
        if response is None:
            logger.warning(f"Failed to fetch {stat_name} ({year}): {url}")
            return pd.DataFrame()
        html_content = response.text
        save_raw_html(html_content, cache_file)

    return parse_stat_html(html_content, stat_name, year)


def parse_stat_html(html: str, stat_name: str, year: int) -> pd.DataFrame:
    """
    Parse the HTML of a PGA Tour stats page into a DataFrame.

    PGA Tour stats pages have a table structure with:
    - Column headers in <thead>
    - Player rows in <tbody>
    - Player names as links in the first data column
    - Stat values in subsequent columns

    Args:
        html: Raw HTML content
        stat_name: Name of the statistic being parsed
        year: Season year

    Returns:
        Cleaned DataFrame
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = []

    # Strategy 1: Look for standard stats table
    table = soup.find("table", class_=re.compile(r"table-styled|stats-table"))
    if table is None:
        # Strategy 2: Look for any table with player data
        tables = soup.find_all("table")
        for t in tables:
            if t.find("a", href=re.compile(r"/players/")):
                table = t
                break

    if table is None:
        # Strategy 3: Try parsing from JSON embedded in script tags
        rows = _try_parse_json_data(soup, stat_name, year)
        if rows:
            return pd.DataFrame(rows)
        logger.warning(f"No data table found for {stat_name} ({year})")
        return pd.DataFrame()

    # Extract headers
    headers = []
    thead = table.find("thead")
    if thead:
        for th in thead.find_all(["th", "td"]):
            headers.append(th.get_text(strip=True))

    # Extract data rows
    tbody = table.find("tbody")
    if tbody is None:
        tbody = table

    for tr in tbody.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if len(cells) < 2:
            continue

        cell_texts = [c.get_text(strip=True) for c in cells]

        # Find player name — usually in a link
        player_link = tr.find("a", href=re.compile(r"/players/|/player/"))
        player_name = clean_player_name(player_link.get_text()) if player_link else None

        if player_name is None:
            # Try to get name from cell text (usually 2nd column)
            for ct in cell_texts[1:3]:
                if ct and not ct.replace(",", "").replace(".", "").isdigit():
                    player_name = clean_player_name(ct)
                    break

        if not player_name:
            continue

        # Parse rank (usually first column)
        rank = parse_number(cell_texts[0], as_type=int)

        # The primary stat value is typically the LAST column in the table.
        # First try the last column explicitly, then fall back to searching.
        stat_value = None

        # Try last column first (most likely the target stat)
        last_val = parse_number(cell_texts[-1])
        if last_val is not None:
            stat_value = last_val
        else:
            # If last column is empty/invalid (e.g., "--"), stat is missing.
            # Only fall back to earlier columns if the last column was truly
            # empty (not a deliberate "--" or "N/A" placeholder).
            if cell_texts[-1].strip() in ("", ):
                for ct in reversed(cell_texts[:-1]):
                    if ct == cell_texts[0] and rank is not None:
                        continue
                    val = parse_number(ct)
                    if val is not None:
                        stat_value = val
                        break

        rows.append({
            "player_name": player_name,
            "stat_name": stat_name,
            "stat_value": stat_value,
            "rank": rank,
            "year": year,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        logger.info(f"  Parsed {len(df)} players for {stat_name} ({year})")
    return df


def _try_parse_json_data(soup: BeautifulSoup, stat_name: str, year: int) -> list[dict]:
    """
    Some pgatour.com pages embed stat data as JSON in <script> tags.
    This is a fallback parser for those pages.
    """
    import json

    rows = []
    for script in soup.find_all("script"):
        text = script.string or ""
        if "statsTable" in text or "playerRows" in text:
            # Try to extract JSON object
            match = re.search(r'(?:statsTable|tableData|playerRows)\s*[:=]\s*(\[.*?\]);', text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(1))
                    for item in data:
                        if isinstance(item, dict):
                            name = item.get("playerName", item.get("name", ""))
                            value = item.get("statValue", item.get("value", None))
                            rank = item.get("rank", None)
                            if name:
                                rows.append({
                                    "player_name": clean_player_name(name),
                                    "stat_name": stat_name,
                                    "stat_value": parse_number(str(value)) if value else None,
                                    "rank": parse_number(str(rank), as_type=int) if rank else None,
                                    "year": year,
                                })
                except json.JSONDecodeError:
                    continue
    return rows


# ============================================================================
# BATCH SCRAPING
# ============================================================================

def scrape_multiple_stats(
    stat_names: list[str],
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Scrape multiple stats across multiple years.

    Args:
        stat_names: List of stat names (keys from STAT_IDS)
        start_year: First season year to scrape
        end_year: Last season year to scrape
        use_cache: Whether to use cached HTML files

    Returns:
        Combined DataFrame with all stats in long format
    """
    all_data = []
    total_tasks = len(stat_names) * (end_year - start_year + 1)
    completed = 0

    logger.info(f"Scraping {len(stat_names)} stats × {end_year - start_year + 1} years = {total_tasks} pages")

    for stat_name in stat_names:
        stat_id = STAT_IDS.get(stat_name)
        if stat_id is None:
            logger.warning(f"Unknown stat: {stat_name}. Skipping.")
            completed += (end_year - start_year + 1)
            continue

        for year in range(start_year, end_year + 1):
            completed += 1
            progress_bar(completed, total_tasks, prefix=f"  {stat_name} {year}")

            df = scrape_stat_page(stat_name, stat_id, year, use_cache=use_cache)
            if not df.empty:
                all_data.append(df)

    print()  # newline after progress bar

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"Total records scraped: {len(combined)}")
        return combined
    else:
        logger.warning("No data scraped.")
        return pd.DataFrame()


def pivot_stats_wide(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long-format stats DataFrame to wide format.

    Input:  player_name | stat_name | stat_value | year
    Output: player_name | year | sg_total | sg_putting | ... (one column per stat)
    """
    if df.empty:
        return df

    wide = df.pivot_table(
        index=["player_name", "year"],
        columns="stat_name",
        values="stat_value",
        aggfunc="first",
    ).reset_index()

    # Flatten multi-level columns
    wide.columns = [col if isinstance(col, str) else col for col in wide.columns]
    wide.columns.name = None

    logger.info(f"Pivoted to wide format: {wide.shape[0]} player-seasons × {wide.shape[1]} columns")
    return wide


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Scrape PGA Tour player statistics")
    parser.add_argument(
        "--stats",
        type=str,
        default=None,
        help="Comma-separated stat names (e.g., sg_total,scoring_avg). Default: model stats",
    )
    parser.add_argument(
        "--all-stats",
        action="store_true",
        help="Scrape all mapped statistics",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=DEFAULT_START_YEAR,
        help=f"First year to scrape (default: {DEFAULT_START_YEAR})",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=DEFAULT_END_YEAR,
        help=f"Last year to scrape (default: {DEFAULT_END_YEAR})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force re-download (ignore cached HTML)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename (default: pga_player_stats_{start}_{end}.csv)",
    )
    parser.add_argument(
        "--wide",
        action="store_true",
        help="Also save wide-format (one column per stat)",
    )

    args = parser.parse_args()

    # Determine which stats to scrape
    if args.all_stats:
        stat_names = list(STAT_IDS.keys())
    elif args.stats:
        stat_names = [s.strip() for s in args.stats.split(",")]
    else:
        stat_names = PREDICTION_MODEL_STATS

    logger.info("=" * 60)
    logger.info("PGA TOUR STATS SCRAPER")
    logger.info(f"Stats: {len(stat_names)} | Years: {args.start_year}-{args.end_year}")
    logger.info("=" * 60)

    # Print stat list
    for sn in stat_names:
        sid = STAT_IDS.get(sn, "???")
        logger.info(f"  • {sn} (ID: {sid})")

    # Scrape
    df = scrape_multiple_stats(
        stat_names=stat_names,
        start_year=args.start_year,
        end_year=args.end_year,
        use_cache=not args.no_cache,
    )

    if df.empty:
        logger.warning("No data collected. Exiting.")
        sys.exit(1)

    # Save long format
    output_name = args.output or f"pga_player_stats_{args.start_year}_{args.end_year}.csv"
    save_csv(df, output_name)

    # Optionally save wide format
    if args.wide:
        wide_df = pivot_stats_wide(df)
        wide_name = output_name.replace(".csv", "_wide.csv")
        save_csv(wide_df, wide_name)

    logger.info("Done!")
    print(f"\n✓ Stats saved to data/processed/{output_name}")
    if args.wide:
        print(f"✓ Wide format saved to data/processed/{wide_name}")


if __name__ == "__main__":
    main()
