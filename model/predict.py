"""Inference module for the Used Car Price Prediction model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from model.preprocess import (
    compute_engineered_features,
    load_metadata,
    preprocess_input,
)

_MODEL_DIR = Path(__file__).resolve().parent
_MODEL_PATH = _MODEL_DIR / "car_price_model.pkl"
_MODEL_CACHE: Any | None = None


def get_model() -> Any:
    """Load and cache the trained RandomForestRegressor model from disk."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if not _MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model file not found at {_MODEL_PATH}. "
                "Please run car_price_prediction.ipynb first."
            )
        _MODEL_CACHE = joblib.load(_MODEL_PATH)
    return _MODEL_CACHE


def _build_insights(
    car_age: int,
    km_per_year: float,
    transmission: str,
    fuel: str,
) -> list[str]:
    """Generate human-readable valuation insights based on key car attributes."""
    insights: list[str] = []

    if car_age <= 5:
        insights.append(
            f"Relatively recent model ({car_age} years old), which strongly preserves resale value."
        )
    elif car_age <= 10:
        insights.append(
            f"Mid-age vehicle ({car_age} years old), reflecting moderate depreciation in the used market."
        )
    else:
        insights.append(
            f"Older vehicle ({car_age} years old), applying steeper age-based depreciation to the estimate."
        )

    if km_per_year < 8000:
        insights.append(
            f"Low annual usage ({km_per_year:,.0f} km/year) indicates lighter wear and supports a higher valuation."
        )
    elif km_per_year <= 15000:
        insights.append(
            f"Typical annual mileage ({km_per_year:,.0f} km/year) aligns with standard market usage."
        )
    else:
        insights.append(
            f"High annual usage ({km_per_year:,.0f} km/year) signals heavier wear and pulls the valuation downward."
        )

    if transmission.lower() == "automatic":
        insights.append(
            "Automatic transmission typically commands a noticeable price premium over comparable manual trims."
        )
    else:
        insights.append(
            "Manual transmission offers broad market liquidity at a more budget-oriented price point."
        )

    fuel_lower = fuel.lower()
    if fuel_lower == "diesel":
        insights.append(
            "Diesel powertrain generally retains stronger resale value for SUVs and high-mileage buyers."
        )
    elif fuel_lower == "petrol":
        insights.append(
            "Petrol powertrain appeals to urban commuters with lower maintenance overhead."
        )
    elif fuel_lower in {"cng", "lpg"}:
        insights.append(
            f"{fuel} fuel configuration targets economy-focused buyers, typically priced below diesel variants."
        )
    else:
        insights.append(
            f"{fuel} powertrain represents a niche segment in this dataset, increasing estimate spread."
        )

    return insights


def inference(data: dict[str, Any]) -> dict[str, Any]:
    """Run price prediction, confidence estimation, and valuation insights.

    Args:
        data: Dictionary with brand, year, km_driven, fuel, seller_type,
            transmission, and owner.

    Returns:
        Structured dictionary with predicted_price, lower_bound, upper_bound,
        car_age, km_per_year, and insights.
    """
    metadata = load_metadata()
    reference_year = int(metadata.get("reference_year", 2026))

    X_processed = preprocess_input(data)
    model = get_model()

    raw_pred = float(model.predict(X_processed)[0])
    predicted_price = max(raw_pred, 0.0)

    if hasattr(model, "estimators_") and model.estimators_:
        tree_preds = [float(tree.predict(X_processed)[0]) for tree in model.estimators_]
        std_pred = float(np.std(tree_preds))
    else:
        std_pred = predicted_price * 0.10

    lower_bound = max(predicted_price - std_pred, 0.0)
    upper_bound = max(predicted_price + std_pred, lower_bound)

    car_age, km_per_year = compute_engineered_features(
        year=int(data["year"]),
        km_driven=float(data["km_driven"]),
        reference_year=reference_year,
    )

    insights = _build_insights(
        car_age=car_age,
        km_per_year=km_per_year,
        transmission=str(data["transmission"]).strip(),
        fuel=str(data["fuel"]).strip(),
    )

    return {
        "predicted_price": round(predicted_price, 2),
        "lower_bound": round(lower_bound, 2),
        "upper_bound": round(upper_bound, 2),
        "car_age": car_age,
        "km_per_year": round(km_per_year, 2),
        "insights": insights,
    }
