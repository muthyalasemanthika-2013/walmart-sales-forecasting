import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Walmart Sales Forecasting",
    page_icon="📈",
    layout="wide"
)

BASE = Path(__file__).parent

st.title("📈 Walmart Weekly Sales Forecasting")
st.write(
    "Time Series Analysis and Machine Learning "
    "for Weekly Retail Sales Prediction"
)

st.info(
    "This dashboard presents the results of the completed "
    "Walmart sales forecasting project."
)

def load_csv(filename):
    path = BASE / filename
    if path.exists():
        return pd.read_csv(path)
    return None

def show_image(filename, title):
    path = BASE / filename
    if path.exists():
        st.subheader(title)
        st.image(str(path), use_container_width=True)

# Model comparison
st.header("1. Model Performance Comparison")

comparison = load_csv("Walmart_Final_Model_Comparison.csv")

if comparison is not None:
    st.dataframe(comparison, use_container_width=True)

    if "Model" in comparison.columns and "MAPE (%)" in comparison.columns:
        chart = comparison.set_index("Model")[["MAPE (%)"]]
        st.bar_chart(chart)
else:
    st.warning("Model comparison file is missing.")

# Forecast results
st.header("2. Forecast Results")

forecast_files = {
    "ARIMA": "Walmart_Forecast_Results.csv",
    "SARIMAX": "Walmart_SARIMAX_Forecast_Results.csv",
    "XGBoost": "Walmart_XGBoost_Forecast_Results.csv"
}

for model, filename in forecast_files.items():
    data = load_csv(filename)

    with st.expander(f"{model} Forecast Results"):
        if data is not None:
            st.dataframe(data, use_container_width=True)
        else:
            st.warning(f"{filename} is missing.")

# Visualizations
st.header("3. Project Visualizations")

show_image("Walmart_Sales_Trend.png", "Weekly Sales Trend")
show_image(
    "Walmart_Seasonal_Decomposition.png",
    "Seasonal Decomposition"
)
show_image(
    "Walmart_Final_Model_Comparison.png",
    "Final Model Comparison"
)
show_image(
    "Walmart_XGBoost_Forecast.png",
    "XGBoost Forecast"
)

# Feature importance
st.header("4. XGBoost Feature Importance")

importance = load_csv("Walmart_XGBoost_Feature_Importance.csv")

if importance is not None:
    st.dataframe(importance, use_container_width=True)

    if {"Feature", "Importance"}.issubset(importance.columns):
        chart = importance.set_index("Feature")[["Importance"]]
        st.bar_chart(chart)
else:
    st.warning("Feature importance file is missing.")

show_image(
    "Walmart_XGBoost_Feature_Importance.png",
    "Feature Importance Graph"
)

st.divider()

st.subheader("Project Conclusion")

st.write(
    "The project compares ARIMA, SARIMAX and XGBoost "
    "using a chronological test dataset. ARIMA achieved "
    "the lowest MAPE in this particular evaluation, "
    "followed closely by XGBoost."
)

st.caption(
    "Results are specific to the dataset and test period "
    "used in this project."
)