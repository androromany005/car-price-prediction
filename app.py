"""Streamlit web application for Used Car Price Prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from model.predict import inference
from model.preprocess import load_metadata

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)


def format_inr(amount: float) -> str:
    """Format a numeric amount cleanly in Indian Rupees (INR)."""
    return f"₹ {amount:,.0f}"


def main() -> None:
    """Render the Used Car Price Predictor Streamlit interface."""
    st.title("🚗 Used Car Price Predictor")
    st.markdown(
        "Estimate the fair market resale value of a used car using a tuned "
        "**Random Forest Regressor** trained on real CarDekho listings."
    )

    try:
        metadata = load_metadata()
    except Exception as exc:
        st.error(
            f"Unable to load model metadata: {exc}. "
            "Ensure `model/metadata.json`, `model/preprocessor.pkl`, and "
            "`model/car_price_model.pkl` are present."
        )
        st.stop()

    currency = metadata.get("currency", "INR")
    metrics = metadata.get("metrics", {})
    r2_val = metrics.get("r2")
    mae_val = metrics.get("mae")
    rmse_val = metrics.get("rmse")

    brands = metadata.get("brands", ["Maruti", "Hyundai", "Other"])
    fuels = metadata.get("fuels", ["Petrol", "Diesel"])
    seller_types = metadata.get("seller_types", ["Individual", "Dealer"])
    transmissions = metadata.get("transmissions", ["Manual", "Automatic"])
    owners = metadata.get("owners", ["First Owner", "Second Owner"])

    min_year = int(metadata.get("min_year", 1995))
    max_year = max(int(metadata.get("max_year", 2026)), 2026)
    default_year = min(max(2017, min_year), max_year)

    min_km = int(metadata.get("min_km_driven", 500))
    max_km = int(metadata.get("max_km_driven", 300000))
    default_km = min(max(45000, min_km), max_km)

    with st.sidebar:
        st.header("Model Performance")
        if r2_val is not None:
            st.success(f"Model Accuracy (Test R²): **{r2_val:.4f}**")
        if mae_val is not None:
            st.info(f"Mean Absolute Error: **{currency} {mae_val:,.0f}**")
        if rmse_val is not None:
            st.info(f"Root Mean Squared Error: **{currency} {rmse_val:,.0f}**")
        st.caption(
            "Predictions include an ensemble confidence range derived from "
            "variance across individual decision trees."
        )

    st.subheader("Enter Vehicle Specifications")
    col1, col2 = st.columns(2)

    with col1:
        brand = st.selectbox("Car Brand", options=brands, index=0)
        year = st.slider(
            "Model Year",
            min_value=min_year,
            max_value=max_year,
            value=default_year,
            step=1,
        )
        km_driven = st.number_input(
            "Kilometers Driven",
            min_value=0,
            max_value=max(max_km * 2, 500000),
            value=default_km,
            step=1000,
        )
        fuel = st.selectbox("Fuel Type", options=fuels, index=0)

    with col2:
        transmission = st.selectbox("Transmission", options=transmissions, index=0)
        seller_type = st.selectbox("Seller Type", options=seller_types, index=0)
        owner = st.selectbox("Owner History", options=owners, index=0)
        st.markdown("<br>", unsafe_allow_html=True)
        predict_clicked = st.button(
            "Estimate Car Price",
            type="primary",
            use_container_width=True,
        )

    if predict_clicked:
        input_data = {
            "brand": brand,
            "year": year,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
        }

        try:
            result = inference(input_data)
        except Exception as exc:
            st.error(f"Prediction failed due to an unexpected error: {exc}")
            return

        st.divider()
        st.subheader("Valuation Results")

        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.metric(
                label=f"Predicted Market Price ({currency})",
                value=format_inr(result["predicted_price"]),
            )
        with m_col2:
            st.metric(
                label="Estimated Confidence Range (Low - High)",
                value=f"{format_inr(result['lower_bound'])} - {format_inr(result['upper_bound'])}",
            )
        with m_col3:
            if r2_val is not None:
                st.metric(
                    label="Model Accuracy Badge (R²)",
                    value=f"{r2_val * 100:.1f}%",
                    delta=f"R² = {r2_val:.4f}",
                )

        st.markdown("#### Vehicle Summary & Derived Features")
        s_col1, s_col2 = st.columns([2, 1])
        with s_col1:
            summary_df = pd.DataFrame(
                [
                    {
                        "Brand": brand,
                        "Year": year,
                        "Fuel": fuel,
                        "Transmission": transmission,
                        "Seller Type": seller_type,
                        "Owner": owner,
                        "KM Driven": f"{km_driven:,.0f} km",
                    }
                ]
            )
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
        with s_col2:
            d1, d2 = st.columns(2)
            d1.metric("Car Age", f"{result['car_age']} yrs")
            d2.metric("Avg KM / Year", f"{result['km_per_year']:,.0f}")

        st.markdown("#### Key Valuation Insights")
        for insight in result["insights"]:
            st.markdown(f"- {insight}")


if __name__ == "__main__":
    main()
