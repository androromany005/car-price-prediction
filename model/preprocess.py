"""Preprocessing utilities for the Used Car Price Prediction model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_MODEL_DIR = Path(__file__).resolve().parent
_METADATA_PATH = _MODEL_DIR / "metadata.json"
_PREPROCESSOR_PATH = _MODEL_DIR / "preprocessor.pkl"

_METADATA_CACHE: dict[str, Any] | None = None
_PREPROCESSOR_CACHE: Any | None = None

REQUIRED_FIELDS = (
    "brand",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
)

DEFAULT_FEATURE_COLUMNS = [
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "km_driven",
    "car_age",
    "km_per_year",
]


def load_metadata() -> dict[str, Any]:
    """Load and cache model metadata from disk."""
    global _METADATA_CACHE
    if _METADATA_CACHE is None:
        if not _METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Model metadata file not found at {_METADATA_PATH}. "
                "Please run car_price_prediction.ipynb first."
            )
        with _METADATA_PATH.open("r", encoding="utf-8") as f:
            _METADATA_CACHE = json.load(f)
    return _METADATA_CACHE


def get_preprocessor() -> Any:
    """Load and cache the fitted scikit-learn ColumnTransformer."""
    global _PREPROCESSOR_CACHE
    if _PREPROCESSOR_CACHE is None:
        if not _PREPROCESSOR_PATH.exists():
            raise FileNotFoundError(
                f"Preprocessor artifact not found at {_PREPROCESSOR_PATH}. "
                "Please run car_price_prediction.ipynb first."
            )
        _PREPROCESSOR_CACHE = joblib.load(_PREPROCESSOR_PATH)
    return _PREPROCESSOR_CACHE


def compute_engineered_features(year: int, km_driven: float, reference_year: int = 2026) -> tuple[int, float]:
    """Compute car_age and km_per_year consistently with training."""
    car_age = max(reference_year - int(year), 0)
    km_per_year = float(km_driven) / max(car_age, 1)
    return car_age, km_per_year


def preprocess_input(data: dict[str, Any]) -> np.ndarray:
    """Validate, engineer features, and transform raw car specs into model features.

    Args:
        data: Dictionary containing keys brand, year, km_driven, fuel,
            seller_type, transmission, and owner.

    Returns:
        Transformed 2D NumPy feature array ready for model prediction.
    """
    missing = [field for field in REQUIRED_FIELDS if field not in data or data[field] is None]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")

    metadata = load_metadata()
    preprocessor = get_preprocessor()

    reference_year = int(metadata.get("reference_year", 2026))
    year = int(data["year"])
    km_driven = float(data["km_driven"])
    if km_driven < 0:
        raise ValueError("km_driven must be non-negative.")

    car_age, km_per_year = compute_engineered_features(
        year=year,
        km_driven=km_driven,
        reference_year=reference_year,
    )

    brand = str(data["brand"]).strip().title()
    known_brands = set(metadata.get("brands", []))
    if known_brands and brand not in known_brands and "Other" in known_brands:
        brand = "Other"

    row = {
        "brand": brand,
        "fuel": str(data["fuel"]).strip(),
        "seller_type": str(data["seller_type"]).strip(),
        "transmission": str(data["transmission"]).strip(),
        "owner": str(data["owner"]).strip(),
        "km_driven": km_driven,
        "car_age": car_age,
        "km_per_year": km_per_year,
    }

    feature_columns = metadata.get("feature_columns", DEFAULT_FEATURE_COLUMNS)
    df_row = pd.DataFrame([row])[feature_columns]
    transformed = preprocessor.transform(df_row)
    return np.asarray(transformed)
