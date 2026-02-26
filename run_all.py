"""
PGA Tour Top-5 Prediction Model — Full Pipeline
=================================================
Runs everything end-to-end:
    1. Scrape data from pgatour.com + ESPN
    2. Build features (temporal-safe)
    3. Train the logistic regression model
    4. Generate predictions / backtest

Usage:
    python run_all.py                      # Full pipeline
    python run_all.py --skip-scrape        # Skip scraping (use existing data)
    python run_all.py --quick              # Quick mode (3 years, core features)
    python run_all.py --predict "Masters"  # Train + predict specific tournament
"""

import argparse
import os
import sys
import subprocess
import time


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def run_step(description: str, command: list[str], cwd: str = PROJECT_ROOT):
    """Run a pipeline step as a subprocess."""
    print()
    print(f"{'━' * 60}")
    print(f"  {description}")
    print(f"{'━' * 60}")

    result = subprocess.run(
        [sys.executable] + command,
        cwd=cwd,
        capture_output=False,
    )

    if result.returncode != 0:
        print(f"\n  ⚠ Step had issues (exit code {result.returncode})")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="PGA Tour Top-5 Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all.py                         Full pipeline from scratch
  python run_all.py --skip-scrape           Use existing data, retrain model
  python run_all.py --quick                 Quick mode (3 years)
  python run_all.py --predict "Masters"     Train + predict specific event
  python run_all.py --backtest 2024         Train + backtest full season
        """,
    )
    parser.add_argument("--skip-scrape", action="store_true", help="Skip data scraping")
    parser.add_argument("--skip-features", action="store_true", help="Skip feature engineering")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training")
    parser.add_argument("--quick", action="store_true", help="Quick mode: 3 years, core features")
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--predict", type=str, default=None, help="Tournament to predict after training")
    parser.add_argument("--backtest", type=int, default=None, help="Year to backtest after training")

    args = parser.parse_args()

    start = time.time()

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║       PGA TOUR TOP-5 PREDICTION MODEL PIPELINE          ║")
    print("║                                                          ║")
    print("║  Scrape → Features → Train → Predict                    ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # --- Step 1: Scrape Data ---
    if not args.skip_scrape:
        scrape_args = ["scraper/run_pipeline.py", f"--start-year={args.start_year}"]
        if args.quick:
            scrape_args.append("--quick")
        run_step("STEP 1: Scraping PGA Tour Data", scrape_args)
    else:
        print("\n  Skipping data scrape (using existing data)")

    # --- Step 2: Build Features ---
    if not args.skip_features:
        run_step("STEP 2: Feature Engineering", ["build_features.py"])
    else:
        print("\n  Skipping feature engineering (using existing features)")

    # --- Step 3: Train Model ---
    if not args.skip_train:
        train_args = ["model/train_model.py", "--tag=latest"]
        if args.quick:
            train_args.append("--features=core")
        run_step("STEP 3: Training Prediction Model", train_args)
    else:
        print("\n  Skipping model training (using existing model)")

    # --- Step 4: Predict / Backtest ---
    if args.predict:
        run_step(
            f"STEP 4: Generating Predictions — {args.predict}",
            ["model/predict.py", f"--tournament={args.predict}", "--top=20"],
        )
    elif args.backtest:
        run_step(
            f"STEP 4: Backtesting — {args.backtest} Season",
            ["model/predict.py", "--backtest", f"--year={args.backtest}"],
        )
    else:
        # Default: backtest most recent year
        run_step(
            "STEP 4: Backtesting Latest Season",
            ["model/predict.py", "--backtest"],
        )

    elapsed = time.time() - start

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║                  PIPELINE COMPLETE ✓                     ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  Total time: {elapsed / 60:.1f} minutes")
    print()
    print("  Output files in data/:")
    print("    processed/     — Stats, results, features")
    print("    predictions/   — Tournament predictions")
    print("    models/        — Saved model artifacts")
    print()


if __name__ == "__main__":
    main()
