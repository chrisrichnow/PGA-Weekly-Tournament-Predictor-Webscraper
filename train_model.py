"""
PGA Tour Top-5 Prediction Model — Training & Evaluation
=========================================================
Trains a logistic regression model to predict whether a player will
finish in the Top 5 of any PGA Tour tournament.

Pipeline:
    1. Load feature-engineered dataset
    2. Handle missing values (imputation)
    3. Train/test split by season (temporal split, NOT random)
    4. Scale features
    5. Train logistic regression with class balancing
    6. Evaluate with classification metrics + calibration
    7. Save model artifacts

Usage:
    python train_model.py
    python train_model.py --test-year 2024
    python train_model.py --features core    # Reduced feature set
"""

import argparse
import os
import sys
import pickle
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    brier_score_loss,
    confusion_matrix,
    log_loss,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from model.feature_engineering import (
    ALL_FEATURES,
    CORE_FEATURES,
)

MODELS_DIR = os.path.join(PROJECT_ROOT, "data", "models")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
os.makedirs(MODELS_DIR, exist_ok=True)


# ============================================================================
# DATA LOADING & PREPARATION
# ============================================================================

def load_feature_dataset(filepath: str = None) -> pd.DataFrame:
    """Load the feature-engineered dataset."""
    if filepath is None:
        # Find the most recent feature file
        candidates = [f for f in os.listdir(PROCESSED_DIR) if f.startswith("model_features_")]
        if not candidates:
            print("ERROR: No feature dataset found. Run build_features.py first.")
            sys.exit(1)
        filepath = os.path.join(PROCESSED_DIR, sorted(candidates)[-1])

    print(f"Loading dataset: {filepath}")
    df = pd.read_csv(filepath)
    print(f"  Shape: {df.shape}")
    print(f"  Years: {df['season_year'].min()}-{df['season_year'].max()}")
    print(f"  Top-5 rate: {df['top_5'].mean():.1%}")
    return df


def prepare_data(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "top_5",
    test_year: int = None,
) -> tuple:
    """
    Prepare train/test split using TEMPORAL splitting.

    This is critical: we split by year, not randomly, because random
    splits would leak future information into training data.

    Args:
        df: Feature dataset
        feature_cols: List of feature column names to use
        target_col: Target variable column
        test_year: Year to use as test set (default: most recent year)

    Returns:
        (X_train, X_test, y_train, y_test, test_df)
    """
    if test_year is None:
        test_year = df["season_year"].max()

    # Filter to features that actually exist in the dataset
    available_features = [f for f in feature_cols if f in df.columns]
    missing = set(feature_cols) - set(available_features)
    if missing:
        print(f"  Warning: {len(missing)} features not available: {sorted(missing)[:5]}...")

    if not available_features:
        print("ERROR: No features available in dataset.")
        sys.exit(1)

    print(f"\n  Using {len(available_features)} features")
    print(f"  Temporal split: train < {test_year} | test = {test_year}")

    # Temporal split
    train_mask = df["season_year"] < test_year
    test_mask = df["season_year"] == test_year

    train_df = df[train_mask].copy()
    test_df = df[test_mask].copy()

    print(f"  Train: {len(train_df)} rows ({train_df['season_year'].min()}-{train_df['season_year'].max()})")
    print(f"  Test:  {len(test_df)} rows ({test_year})")
    print(f"  Train Top-5 rate: {train_df[target_col].mean():.1%}")
    print(f"  Test  Top-5 rate: {test_df[target_col].mean():.1%}")

    X_train = train_df[available_features]
    X_test = test_df[available_features]
    y_train = train_df[target_col].astype(int)
    y_test = test_df[target_col].astype(int)

    return X_train, X_test, y_train, y_test, test_df, available_features


# ============================================================================
# MODEL TRAINING
# ============================================================================

def build_model_pipeline() -> Pipeline:
    """
    Build the sklearn Pipeline:
        1. SimpleImputer — fill missing values with median
        2. StandardScaler — normalize features to zero mean, unit variance
        3. LogisticRegression — with class_weight='balanced' to handle
           the ~5% positive rate for Top-5 finishes
    """
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )),
    ])
    return pipeline


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple:
    """
    Train the logistic regression model and return predictions.

    Returns:
        (pipeline, y_pred_proba, y_pred)
    """
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    pipeline = build_model_pipeline()
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    print(f"  Model trained on {len(X_train)} samples")
    print(f"  Predictions generated for {len(X_test)} samples")

    return pipeline, y_pred_proba, y_pred


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(
    y_test: pd.Series,
    y_pred_proba: np.ndarray,
    y_pred: np.ndarray,
    feature_names: list[str],
    pipeline: Pipeline,
) -> dict:
    """
    Comprehensive model evaluation.

    Metrics:
        - ROC-AUC: Overall discrimination ability
        - Brier Score: Calibration of probabilities
        - Log Loss: Probabilistic accuracy
        - Precision/Recall at various thresholds
        - Top-N accuracy: Of the N highest-probability picks, how many hit?
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    metrics = {}

    # Core metrics
    metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba)
    metrics["brier_score"] = brier_score_loss(y_test, y_pred_proba)
    metrics["log_loss"] = log_loss(y_test, y_pred_proba)

    print(f"\n  ROC-AUC:     {metrics['roc_auc']:.4f}")
    print(f"  Brier Score: {metrics['brier_score']:.4f}  (lower is better)")
    print(f"  Log Loss:    {metrics['log_loss']:.4f}  (lower is better)")

    # Classification report
    print(f"\n  Classification Report:")
    report = classification_report(y_test, y_pred, target_names=["Not Top-5", "Top-5"])
    print("  " + report.replace("\n", "\n  "))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"    FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")

    # Top-N accuracy (most useful for this use case)
    print(f"\n  Top-N Prediction Accuracy:")
    for n in [5, 10, 20, 50]:
        if len(y_pred_proba) >= n:
            top_n_idx = np.argsort(y_pred_proba)[-n:]
            top_n_actual = y_test.iloc[top_n_idx].sum()
            metrics[f"top_{n}_hits"] = int(top_n_actual)
            metrics[f"top_{n}_precision"] = top_n_actual / n
            print(f"    Top {n:2d} picks: {top_n_actual}/{n} actual Top-5 ({top_n_actual/n:.0%})")

    # Feature importance (logistic regression coefficients)
    print(f"\n  Top 10 Feature Importances:")
    classifier = pipeline.named_steps["classifier"]
    coef = classifier.coef_[0]
    importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef,
        "abs_importance": np.abs(coef),
    }).sort_values("abs_importance", ascending=False)

    for _, row in importance.head(10).iterrows():
        direction = "+" if row["coefficient"] > 0 else "-"
        print(f"    {direction} {row['feature']:35s}  {row['coefficient']:+.4f}")

    metrics["feature_importance"] = importance.to_dict(orient="records")

    return metrics


# ============================================================================
# SAVE / LOAD MODEL
# ============================================================================

def save_model(pipeline: Pipeline, feature_names: list[str], metrics: dict, tag: str = ""):
    """Save model pipeline, feature list, and metrics to disk."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"model_{tag}_" if tag else f"model_{timestamp}_"

    # Save pipeline
    pipeline_path = os.path.join(MODELS_DIR, f"{prefix}pipeline.pkl")
    with open(pipeline_path, "wb") as f:
        pickle.dump(pipeline, f)

    # Save feature names
    features_path = os.path.join(MODELS_DIR, f"{prefix}features.json")
    with open(features_path, "w") as f:
        json.dump(feature_names, f, indent=2)

    # Save metrics
    metrics_path = os.path.join(MODELS_DIR, f"{prefix}metrics.json")
    serializable = {k: v for k, v in metrics.items() if k != "feature_importance"}
    with open(metrics_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)

    print(f"\n  Model saved to {MODELS_DIR}/")
    print(f"    Pipeline:  {os.path.basename(pipeline_path)}")
    print(f"    Features:  {os.path.basename(features_path)}")
    print(f"    Metrics:   {os.path.basename(metrics_path)}")

    return pipeline_path


def load_model(tag: str = "") -> tuple:
    """Load model pipeline and feature names from disk."""
    candidates = [f for f in os.listdir(MODELS_DIR) if f.endswith("pipeline.pkl")]
    if tag:
        candidates = [f for f in candidates if tag in f]

    if not candidates:
        print("ERROR: No saved model found. Run train_model.py first.")
        return None, None

    pipeline_file = sorted(candidates)[-1]
    prefix = pipeline_file.replace("pipeline.pkl", "")

    pipeline_path = os.path.join(MODELS_DIR, pipeline_file)
    features_path = os.path.join(MODELS_DIR, f"{prefix}features.json")

    with open(pipeline_path, "rb") as f:
        pipeline = pickle.load(f)

    with open(features_path, "r") as f:
        feature_names = json.load(f)

    print(f"  Loaded model: {pipeline_file}")
    return pipeline, feature_names


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train PGA Tour Top-5 Prediction Model")
    parser.add_argument("--data", type=str, default=None, help="Path to feature dataset CSV")
    parser.add_argument("--test-year", type=int, default=None, help="Year for test set")
    parser.add_argument(
        "--features",
        choices=["all", "core"],
        default="core",
        help="Feature set to use (default: core)",
    )
    parser.add_argument("--tag", type=str, default="latest", help="Tag for saved model files")

    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║       PGA TOUR TOP-5 PREDICTION MODEL — TRAINING        ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # Load data
    df = load_feature_dataset(args.data)

    # Select features
    feature_cols = ALL_FEATURES if args.features == "all" else CORE_FEATURES

    # Prepare data
    X_train, X_test, y_train, y_test, test_df, available_features = prepare_data(
        df, feature_cols, test_year=args.test_year
    )

    # Train
    pipeline, y_pred_proba, y_pred = train_model(X_train, y_train, X_test, y_test)

    # Evaluate
    metrics = evaluate_model(y_test, y_pred_proba, y_pred, available_features, pipeline)

    # Save
    save_model(pipeline, available_features, metrics, tag=args.tag)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
