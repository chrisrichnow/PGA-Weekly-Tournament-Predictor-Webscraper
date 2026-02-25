"""
PGA Tour Web Scraper - Configuration
=====================================
Central configuration for all PGA Tour scraping modules.
Contains stat IDs, URL patterns, and scraper settings.
"""

import os
from datetime import datetime

# ============================================================================
# DIRECTORY CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Create directories
for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================================
# REQUEST SETTINGS
# ============================================================================
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.pgatour.com/",
    "Origin": "https://www.pgatour.com",
}

# Be respectful — delay between requests (seconds)
REQUEST_DELAY = 1.5
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

# ============================================================================
# PGA TOUR URL PATTERNS
# ============================================================================

# Legacy HTML stats pages (still work for many stats)
STATS_URL_TEMPLATE = "https://www.pgatour.com/stats/stat.{stat_id}.y{year}.html"

# Tournament schedule / leaderboard
SCHEDULE_URL = "https://www.pgatour.com/tournaments"
LEADERBOARD_URL_TEMPLATE = "https://www.pgatour.com/tournaments/{tournament_slug}/leaderboard"

# JSON data endpoints (used internally by pgatour.com)
STATS_JSON_URL = "https://statdata.pgatour.com/r/{tournament_id}/leaderboard-v2mini.json"

# Current season
CURRENT_YEAR = datetime.now().year
DEFAULT_START_YEAR = 2015
DEFAULT_END_YEAR = CURRENT_YEAR

# ============================================================================
# PGA TOUR STAT IDs — Comprehensive mapping
# ============================================================================
# These IDs correspond to pgatour.com/stats/stat.{ID}.html
# Organized by category for your prediction model

STAT_IDS = {
    # === STROKES GAINED (Key predictive features) ===
    "sg_total": "02675",
    "sg_tee_to_green": "02674",
    "sg_off_the_tee": "02567",
    "sg_approach": "02568",
    "sg_around_the_green": "02569",
    "sg_putting": "02564",

    # === OFF THE TEE ===
    "driving_distance": "101",
    "driving_accuracy": "102",

    # === APPROACH THE GREEN ===
    "greens_in_regulation": "103",
    "proximity_to_hole": "374",
    "gir_from_fairway": "02330",
    "gir_from_rough": "02331",

    # === AROUND THE GREEN ===
    "scrambling": "130",
    "sand_save_pct": "111",

    # === PUTTING ===
    "putts_per_round": "104",
    "one_putt_pct": "413",
    "three_putt_avoidance": "426",
    "putting_avg": "104",

    # === SCORING ===
    "scoring_avg": "120",
    "scoring_avg_adjusted": "02417",
    "birdie_avg": "156",
    "eagles_total": "107",
    "bogey_avoidance": "02415",
    "par3_scoring": "142",
    "par4_scoring": "143",
    "par5_scoring": "144",
    "bounce_back": "160",

    # === MONEY / FINISHES ===
    "top_10_finishes": "138",
    "cuts_made": "115",
    "wins": "109",
    "official_money": "110",
    "fedex_cup_points": "02394",

    # === POINTS / RANKINGS ===
    "world_golf_ranking": "127",
}

# Stats most relevant for Top-5 prediction model
PREDICTION_MODEL_STATS = [
    "sg_total",
    "sg_tee_to_green",
    "sg_off_the_tee",
    "sg_approach",
    "sg_around_the_green",
    "sg_putting",
    "driving_distance",
    "driving_accuracy",
    "greens_in_regulation",
    "scrambling",
    "putts_per_round",
    "scoring_avg",
    "birdie_avg",
    "bogey_avoidance",
    "top_10_finishes",
    "cuts_made",
    "fedex_cup_points",
]

# ============================================================================
# MAJOR CHAMPIONSHIP TOURNAMENT IDs (for leaderboard scraping)
# ============================================================================
MAJOR_TOURNAMENTS = {
    "masters": {
        "name": "The Masters Tournament",
        "slug": "masters-tournament",
        "espn_id_base": 401,  # ESPN IDs vary by year
        "course": "Augusta National Golf Club",
    },
    "pga_championship": {
        "name": "PGA Championship",
        "slug": "pga-championship",
        "course": "Varies",
    },
    "us_open": {
        "name": "U.S. Open",
        "slug": "us-open",
        "course": "Varies",
    },
    "the_open": {
        "name": "The Open Championship",
        "slug": "the-open",
        "course": "Varies",
    },
}

# ============================================================================
# ESPN CONFIGURATION (backup data source for leaderboards)
# ============================================================================
ESPN_LEADERBOARD_URL = "https://www.espn.com/golf/leaderboard/_/tournamentId/{tournament_id}"
ESPN_SCHEDULE_URL = "https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard"
ESPN_STATS_URL = "https://site.api.espn.com/apis/site/v2/sports/golf/pga/statistics"

# ============================================================================
# LOGGING
# ============================================================================
LOG_FILE = os.path.join(LOGS_DIR, f"scraper_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
