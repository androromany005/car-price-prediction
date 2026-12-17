"""Used Car Price Prediction model package."""

from model.predict import inference
from model.preprocess import preprocess_input

__all__ = ["inference", "preprocess_input"]
