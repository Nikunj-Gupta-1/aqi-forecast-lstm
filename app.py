"""
Streamlit demo app for the AQI LSTM project.

Run after training:
    streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"


class AQILSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 48, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=0.15,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


def scale(values, data_min, data_max):
    return (values - data_min) / (data_max - data_min + 1e-8)


def inverse_scale(values, data_min, data_max):
    return values * (data_max - data_min + 1e-8) + data_min


def rush_hour_score(timestamp: pd.Timestamp) -> float:
    hour = int(timestamp.hour)
    is_weekday = timestamp.weekday() < 5

    if not is_weekday:
        return 0.20
    if 7 <= hour <= 10:
        return 1.00
    if 17 <= hour <= 20:
        return 0.95
    if 11 <= hour <= 16:
        return 0.45
    if 21 <= hour <= 23:
        return 0.25
    return 0.10


@st.cache_resource
def load_model():
    model_path = ARTIFACT_DIR / "aqi_lstm_mode_b.pt"
    if not model_path.exists():
        return None, None

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = AQILSTM(input_size=len(checkpoint["feature_cols"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def refresh_time_features(row: dict, ts: pd.Timestamp) -> dict:
    row["hour_sin"] = np.sin(2 * np.pi * ts.hour / 24)
    row["hour_cos"] = np.cos(2 * np.pi * ts.hour / 24)
    row["month_sin"] = np.sin(2 * np.pi * ts.month / 12)
    row["month_cos"] = np.cos(2 * np.pi * ts.month / 12)
    row["is_weekend"] = float(ts.weekday() >= 5)
    return row


def forecast_next_hours(model, checkpoint, history_df: pd.DataFrame, hours: int, traffic_multiplier: float):
    feature_cols = checkpoint["feature_cols"]
    feature_min = np.array(checkpoint["feature_min"])
    feature_max = np.array(checkpoint["feature_max"])
    target_min = checkpoint["target_min"][0]
    target_max = checkpoint["target_max"][0]

    working = history_df.copy()
    predictions = []

    for _ in range(hours):
        last_24 = working.tail(24)[feature_cols].values.astype(float)
        x_scaled = scale(last_24, feature_min, feature_max)
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            pred_scaled = model(x_tensor).numpy()[0][0]
        pred_aqi = float(inverse_scale(pred_scaled, target_min, target_max))

        next_time = pd.to_datetime(working["timestamp"].iloc[-1]) + pd.Timedelta(hours=1)
        last = working.iloc[-1].to_dict()
        next_row = dict(last)
        next_row["timestamp"] = next_time
        next_row["AQI"] = pred_aqi

        # Keep recent pollutant values stable for a simple demo.
        for col in ["PM2.5", "PM10", "NO2", "CO", "O3", "SO2"]:
            if col in working.columns:
                next_row[col] = float(working[col].tail(6).mean())

        if "traffic" in feature_cols:
            base_traffic = float(working["traffic"].tail(6).mean())
            time_effect = rush_hour_score(next_time)
            next_row["traffic"] = np.clip((0.75 * base_traffic + 0.25 * time_effect) * traffic_multiplier, 0, 1)

        next_row = refresh_time_features(next_row, next_time)
        working = pd.concat([working, pd.DataFrame([next_row])], ignore_index=True)

        predictions.append(
            {
                "timestamp": next_time,
                "predicted_AQI": pred_aqi,
                "traffic": next_row.get("traffic", np.nan),
            }
        )

    return pd.DataFrame(predictions)


def aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


st.set_page_config(page_title="AQI LSTM Demo", layout="wide")

st.title("AQI Forecast Demo using LSTM")
st.write(
    "This demo predicts future AQI using a 24-hour LSTM window. "
    "Mode B adds an estimated traffic feature built from real pollutant columns "
    "such as PM10, NO2, CO, and rush-hour timing."
)

model, checkpoint = load_model()
if model is None:
    st.error("Model not found. First run: python train_demo.py --csv processed_aqi_data.csv")
    st.stop()

recent_df = pd.read_csv(ARTIFACT_DIR / "recent_data.csv")
recent_df["timestamp"] = pd.to_datetime(recent_df["timestamp"])

metrics_path = ARTIFACT_DIR / "metrics.csv"
if metrics_path.exists():
    st.subheader("Model comparison")
    st.dataframe(pd.read_csv(metrics_path), use_container_width=True)

st.subheader("Forecast controls")
col1, col2, col3 = st.columns(3)

with col1:
    forecast_hours = st.slider("Forecast horizon", min_value=1, max_value=12, value=6)

with col2:
    traffic_setting = st.selectbox(
        "Traffic scenario",
        ["Normal estimated traffic", "Low traffic", "Rush-hour traffic"],
    )

with col3:
    show_raw = st.checkbox("Show recent input rows", value=False)

traffic_multiplier = {
    "Low traffic": 0.60,
    "Normal estimated traffic": 1.00,
    "Rush-hour traffic": 1.35,
}[traffic_setting]

pred_df = forecast_next_hours(model, checkpoint, recent_df, forecast_hours, traffic_multiplier)

latest_pred = pred_df["predicted_AQI"].iloc[0]
st.metric("Next-hour predicted AQI", f"{latest_pred:.1f}", aqi_category(latest_pred))

chart_history = recent_df.tail(48)[["timestamp", "AQI"]].rename(columns={"AQI": "Actual recent AQI"})
chart_pred = pred_df[["timestamp", "predicted_AQI"]].rename(columns={"predicted_AQI": "Predicted AQI"})
chart_df = pd.merge(chart_history, chart_pred, on="timestamp", how="outer").set_index("timestamp")

st.subheader("Recent AQI and predicted future AQI")
st.line_chart(chart_df)

st.subheader("Forecast table")
st.dataframe(pred_df, use_container_width=True)

st.info(
    "Demo point: Mode B adds an estimated traffic feature. "
    "The training script prints the RMSE improvement so you can show the impact quantitatively."
)

if show_raw:
    st.subheader("Recent input data")
    st.dataframe(recent_df, use_container_width=True)
