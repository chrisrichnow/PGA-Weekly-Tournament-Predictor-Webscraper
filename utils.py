"""
PGA Tour Web Scraper - Utilities
=================================
Shared helper functions: HTTP requests, logging, rate limiting, data I/O.
"""

import time
import logging
import requests
import pandas as pd
from functools import wraps
from config import (
    REQUEST_HEADERS,
    REQUEST_DELAY,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    LOG_FILE,
    RAW_DIR,
    PROCESSED_DIR,
)

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logger(name: str = "pga_scraper") -> logging.Logger:
    """Configure and return a logger that writes to both file and console."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(LOG_FILE)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


logger = setup_logger()


# ============================================================================
# RATE LIMITING
# ============================================================================

_last_request_time = 0.0


def rate_limit():
    """Enforce minimum delay between HTTP requests."""
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < REQUEST_DELAY:
        sleep_time = REQUEST_DELAY - elapsed
        logger.debug(f"Rate limiting: sleeping {sleep_time:.2f}s")
        time.sleep(sleep_time)
    _last_request_time = time.time()


# ============================================================================
# HTTP HELPERS
# ============================================================================

def fetch_url(url: str, params: dict = None, return_json: bool = False):
    """
    Fetch a URL with retries, rate limiting, and error handling.

    Args:
        url: The URL to fetch
        params: Optional query parameters
        return_json: If True, parse response as JSON

    Returns:
        requests.Response object or parsed JSON dict, or None on failure
    """
    for attempt in range(1, MAX_RETRIES + 1):
        rate_limit()
        try:
            logger.debug(f"GET {url} (attempt {attempt}/{MAX_RETRIES})")
            response = requests.get(
                url,
                headers=REQUEST_HEADERS,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )

            if response.status_code == 200:
                logger.debug(f"  -> 200 OK ({len(response.content)} bytes)")
                return response.json() if return_json else response

            elif response.status_code == 404:
                logger.warning(f"  -> 404 Not Found: {url}")
                return None

            elif response.status_code == 429:
                wait = min(60, 2 ** attempt * 5)
                logger.warning(f"  -> 429 Rate limited. Waiting {wait}s...")
                time.sleep(wait)

            else:
                logger.warning(f"  -> {response.status_code}: {url}")

        except requests.exceptions.Timeout:
            logger.warning(f"  -> Timeout on attempt {attempt}")
        except requests.exceptions.ConnectionError:
            logger.warning(f"  -> Connection error on attempt {attempt}")
            time.sleep(2 ** attempt)
        except Exception as e:
            logger.error(f"  -> Unexpected error: {e}")

    logger.error(f"Failed after {MAX_RETRIES} attempts: {url}")
    return None


def fetch_json(url: str, params: dict = None) -> dict | None:
    """Convenience wrapper for JSON endpoints."""
    return fetch_url(url, params=params, return_json=True)


# ============================================================================
# DATA I/O HELPERS
# ============================================================================

def save_csv(df: pd.DataFrame, filename: str, directory: str = None, index: bool = False):
    """
    Save a DataFrame to CSV with logging.

    Args:
        df: DataFrame to save
        filename: Name of the CSV file
        directory: Directory to save in (default: PROCESSED_DIR)
        index: Whether to include the DataFrame index
    """
    import os

    if directory is None:
        directory = PROCESSED_DIR

    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    df.to_csv(filepath, index=index)
    logger.info(f"Saved {len(df)} rows -> {filepath}")
    return filepath


def load_csv(filename: str, directory: str = None) -> pd.DataFrame | None:
    """Load a CSV file into a DataFrame."""
    import os

    if directory is None:
        directory = PROCESSED_DIR

    filepath = os.path.join(directory, filename)
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} rows <- {filepath}")
        return df
    else:
        logger.warning(f"File not found: {filepath}")
        return None


def save_raw_html(content: str, filename: str):
    """Cache raw HTML to disk for re-parsing without re-fetching."""
    import os

    filepath = os.path.join(RAW_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    logger.debug(f"Cached HTML -> {filepath}")


def load_raw_html(filename: str) -> str | None:
    """Load cached HTML from disk."""
    import os

    filepath = os.path.join(RAW_DIR, filename)
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    return None


# ============================================================================
# DATA CLEANING HELPERS
# ============================================================================

def clean_player_name(name: str) -> str:
    """Standardize player name formatting."""
    if not name:
        return ""
    # Remove extra whitespace
    name = " ".join(name.strip().split())
    # Remove trailing commas or periods
    name = name.strip(",. ")
    return name


def parse_number(value: str, as_type=float):
    """
    Parse a numeric string, handling commas, dollar signs, percentages, etc.

    Args:
        value: String to parse (e.g., "$1,234,567" or "68.5%" or "T5")
        as_type: Type to cast to (float or int)

    Returns:
        Parsed number or None
    """
    if not value or value in ("--", "-", "N/A", ""):
        return None
    try:
        cleaned = str(value).strip()
        cleaned = cleaned.replace("$", "").replace(",", "").replace("%", "")
        cleaned = cleaned.replace("'", "").replace('"', "")
        # Handle tied positions like "T5"
        if cleaned.startswith("T"):
            cleaned = cleaned[1:]
        return as_type(cleaned)
    except (ValueError, TypeError):
        return None


def parse_position(pos_str: str) -> int | None:
    """
    Parse tournament position strings like 'T5', '1', 'CUT', 'WD', 'DQ'.

    Returns integer position or None for non-finishes.
    """
    if not pos_str:
        return None
    pos = str(pos_str).strip().upper()
    if pos in ("CUT", "MC", "WD", "DQ", "DNS", "MDF", "--", ""):
        return None
    pos = pos.replace("T", "")
    try:
        return int(pos)
    except ValueError:
        return None


# ============================================================================
# PROGRESS DISPLAY
# ============================================================================

def progress_bar(current: int, total: int, prefix: str = "", width: int = 40):
    """Print a simple progress bar to the console."""
    pct = current / total if total > 0 else 0
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    print(f"\r{prefix} |{bar}| {current}/{total} ({pct:.0%})", end="", flush=True)
    if current >= total:
        print()
