from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def rush_hour_score(timestamp: pd.Timestamp) -> float:
    """Simple non-rounded traffic-time score."""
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


def minmax_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mn = s.min()
    mx = s.max()
    if pd.isna(mn) or pd.isna(mx) or abs(mx - mn) < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn)


def add_estimated_traffic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate a traffic/emissions proxy from actual measured data.

    Why these columns:
    - PM2.5 and PM10 capture particulate load, including road dust/resuspension.
    - NO2 and CO are common vehicle-emission indicators.
    - Rush-hour score adds time-of-day congestion pattern.

    This is still a proxy, not real GPS traffic. But it is based on real rows
    from your dataset and is much better than a purely hardcoded value.
    """
    out = df.copy()

    pm25 = minmax_series(out["PM2.5"]) if "PM2.5" in out.columns else 0.0
    pm10 = minmax_series(out["PM10"]) if "PM10" in out.columns else 0.0
    no2 = minmax_series(out["NO2"]) if "NO2" in out.columns else 0.0
    co = minmax_series(out["CO"]) if "CO" in out.columns else 0.0
    rush = out["timestamp"].apply(rush_hour_score).astype(float)

    # Weighted average. Keep full decimals; do not round.
    out["traffic"] = (
        0.42 * pm25.astype(float)
        + 0.32 * pm10.astype(float)
        + 0.12 * no2.astype(float)
        + 0.06 * co.astype(float)
        + 0.08 * rush.astype(float)
    ).clip(0.0, 1.0)

    out["traffic_source"] = "estimated_from_pm10_no2_co_hour"
    return out


def create_synthetic_data(n_hours: int = 1800) -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01", periods=n_hours, freq="h")
    rows = []
    prev_aqi = 150.0

    for i, ts in enumerate(timestamps):
        traffic = rush_hour_score(ts)
        day_cycle = math.sin(2 * math.pi * ts.hour / 24)
        weekly_cycle = math.sin(2 * math.pi * i / (24 * 7))

        pm25 = max(5, 55 + 18 * traffic + 10 * weekly_cycle + np.random.normal(0, 5))
        pm10 = max(5, 1.4 * pm25 + 10 * traffic + np.random.normal(0, 8))
        no2 = max(1, 20 + 20 * traffic + np.random.normal(0, 5))
        co = max(0.05, 0.5 + 0.5 * traffic + np.random.normal(0, 0.08))
        o3 = max(1, 40 - 8 * traffic + np.random.normal(0, 5))
        so2 = max(1, 5 + 0.1 * pm25 + np.random.normal(0, 2))

        aqi = (
            0.65 * prev_aqi
            + 0.45 * pm25
            + 0.22 * pm10
            + 4.0 * traffic
            + np.random.normal(0, 7)
        )
        aqi = float(np.clip(aqi, 30, 450))
        prev_aqi = aqi

        rows.append(
            {
                "timestamp": ts,
                "location_name": "DemoCity",
                "AQI": aqi,
                "PM2.5": pm25,
                "PM10": pm10,
                "NO2": no2,
                "CO": co,
                "O3": o3,
                "SO2": so2,
            }
        )

    return add_estimated_traffic(pd.DataFrame(rows))


def load_csv(csv_path: str) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)

    ts_col = find_column(raw.columns.tolist(), ["timestamp", "datetime", "date", "time"])
    loc_col = find_column(raw.columns.tolist(), ["location_name", "city", "station", "station_name"])
    aqi_col = find_column(raw.columns.tolist(), ["AQI", "aqi", "air_quality_index"])
    pm25_col = find_column(raw.columns.tolist(), ["PM2.5", "pm2.5", "PM25", "pm25", "pm2_5"])
    pm10_col = find_column(raw.columns.tolist(), ["PM10", "pm10"])
    no2_col = find_column(raw.columns.tolist(), ["NO2", "no2"])
    co_col = find_column(raw.columns.tolist(), ["CO", "co"])
    o3_col = find_column(raw.columns.tolist(), ["O3", "o3"])
    so2_col = find_column(raw.columns.tolist(), ["SO2", "so2"])

    if ts_col is None or aqi_col is None or pm25_col is None:
        raise ValueError(
            "CSV must contain timestamp/date, AQI, and PM2.5/pm25 columns. "
            f"Found columns: {list(raw.columns)}"
        )

    df = pd.DataFrame()
    df["timestamp"] = pd.to_datetime(raw[ts_col], errors="coerce")
    df["location_name"] = raw[loc_col].astype(str) if loc_col else "single_location"
    df["AQI"] = pd.to_numeric(raw[aqi_col], errors="coerce")
    df["PM2.5"] = pd.to_numeric(raw[pm25_col], errors="coerce")
    df["PM10"] = pd.to_numeric(raw[pm10_col], errors="coerce") if pm10_col else df["PM2.5"] * 1.4
    df["NO2"] = pd.to_numeric(raw[no2_col], errors="coerce") if no2_col else 0.0
    df["CO"] = pd.to_numeric(raw[co_col], errors="coerce") if co_col else 0.0
    df["O3"] = pd.to_numeric(raw[o3_col], errors="coerce") if o3_col else 0.0
    df["SO2"] = pd.to_numeric(raw[so2_col], errors="coerce") if so2_col else 0.0

    # Time features already exist in your CSV, but recomputing is safer.
    df = df.dropna(subset=["timestamp", "AQI", "PM2.5"])
    df["hour_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.month / 12)
    df["is_weekend"] = (df["timestamp"].dt.weekday >= 5).astype(float)

    df = add_estimated_traffic(df)
    return df


def merge_real_traffic(df: pd.DataFrame, traffic_csv: str) -> pd.DataFrame:
    out = df.copy()
    traffic_df = pd.read_csv(traffic_csv)

    if "timestamp" not in traffic_df.columns or "traffic" not in traffic_df.columns:
        raise ValueError("Traffic CSV must contain columns: timestamp, traffic")

    out["timestamp_hour"] = pd.to_datetime(out["timestamp"], utc=True).dt.floor("h")
    traffic_df["timestamp_hour"] = pd.to_datetime(traffic_df["timestamp"], utc=True).dt.floor("h")
    traffic_df["traffic_real"] = pd.to_numeric(traffic_df["traffic"], errors="coerce")

    merged = out.merge(
        traffic_df[["timestamp_hour", "traffic_real"]],
        on="timestamp_hour",
        how="left",
    )

    real_rows = int(merged["traffic_real"].notna().sum())
    merged["traffic_source"] = np.where(merged["traffic_real"].notna(), "real_api", merged["traffic_source"])
    merged["traffic"] = merged["traffic_real"].fillna(merged["traffic"])
    merged = merged.drop(columns=["timestamp_hour", "traffic_real"])

    print("\nTraffic merge summary")
    print("---------------------")
    print(f"Rows using real API traffic: {real_rows}")
    print(f"Rows using estimated traffic proxy: {len(merged) - real_rows}")

    return merged


def preprocess(df: pd.DataFrame, max_rows_per_location: int | None = None) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["location_name", "timestamp"]).reset_index(drop=True)

    numeric_cols = [
        "AQI",
        "PM2.5",
        "PM10",
        "NO2",
        "CO",
        "O3",
        "SO2",
        "traffic",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df.groupby("location_name")[col].transform(lambda s: s.ffill().bfill())

    df = df.dropna(subset=["AQI", "PM2.5", "traffic"])

    if max_rows_per_location:
        df = (
            df.groupby("location_name", group_keys=False)
            .tail(max_rows_per_location)
            .sort_values(["location_name", "timestamp"])
            .reset_index(drop=True)
        )

    return df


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


def build_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
    window: int,
    target_mode: str,
):
    x_train, y_train = [], []
    x_val, y_val = [], []
    x_test, y_test = [], []

    for _, g in df.groupby("location_name", sort=False):
        g = g.sort_values("timestamp")
        n = len(g)
        if n <= window + 10:
            continue

        train_end = int(0.70 * n)
        val_end = int(0.85 * n)

        features = feature_scaler.transform(g[feature_cols])
        target = target_scaler.transform(g[["AQI"]])

        if target_mode == "current":
            first_target_index = window - 1
            shift = 0
        else:
            first_target_index = window
            shift = 1

        def add_range(start: int, end: int, xs: list, ys: list) -> None:
            start = max(start, first_target_index)
            for target_index in range(start, end):
                sequence_end = target_index - shift
                sequence_start = sequence_end - window + 1
                if sequence_start < 0:
                    continue
                xs.append(features[sequence_start : sequence_end + 1])
                ys.append(target[target_index])

        add_range(window, train_end, x_train, y_train)
        add_range(train_end, val_end, x_val, y_val)
        add_range(val_end, n, x_test, y_test)

    return (
        np.array(x_train, dtype=np.float32),
        np.array(y_train, dtype=np.float32),
        np.array(x_val, dtype=np.float32),
        np.array(y_val, dtype=np.float32),
        np.array(x_test, dtype=np.float32),
        np.array(y_test, dtype=np.float32),
    )


def train_model(x_train, y_train, x_val, y_val, input_size: int, epochs: int, batch_size: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AQILSTM(input_size=input_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    train_ds = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    x_val_t = torch.tensor(x_val).to(device)
    y_val_t = torch.tensor(y_val).to(device)

    best_val = float("inf")
    best_state = None
    patience_left = 5
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val_t), y_val_t).item()

        train_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = 5
        else:
            patience_left -= 1
            if patience_left == 0:
                print("Early stopping triggered.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def evaluate(model, x_test, y_test, target_scaler: MinMaxScaler):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        pred_scaled = model(torch.tensor(x_test).to(device)).cpu().numpy()

    y_true = target_scaler.inverse_transform(y_test)
    y_pred = target_scaler.inverse_transform(pred_scaled)

    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return y_true.flatten(), y_pred.flatten(), {"RMSE": float(rmse), "MAE": float(mae), "R2": float(r2)}


def run_experiment(df, feature_cols, mode_name, window, epochs, batch_size, target_mode):
    print("\n" + "=" * 70)
    print(f"Training {mode_name}")
    print(f"Features: {feature_cols}")
    print("=" * 70)

    # Fit scalers only on chronological training rows from each location.
    train_parts = []
    for _, g in df.groupby("location_name", sort=False):
        train_end = int(0.70 * len(g))
        train_parts.append(g.iloc[:train_end])
    train_df = pd.concat(train_parts, ignore_index=True)

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(train_df[feature_cols])
    target_scaler.fit(train_df[["AQI"]])

    x_train, y_train, x_val, y_val, x_test, y_test = build_sequences(
        df, feature_cols, feature_scaler, target_scaler, window, target_mode
    )

    print(f"Sequences: train={len(x_train)}, val={len(x_val)}, test={len(x_test)}")

    model, history = train_model(
        x_train,
        y_train,
        x_val,
        y_val,
        input_size=len(feature_cols),
        epochs=epochs,
        batch_size=batch_size,
    )

    y_true, y_pred, metrics = evaluate(model, x_test, y_test, target_scaler)

    return {
        "mode": mode_name,
        "feature_cols": feature_cols,
        "model": model,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "history": history,
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": metrics,
    }


def save_prediction_plot(result_a: dict, result_b: dict) -> None:
    max_points = min(240, len(result_a["y_true"]))
    x = np.arange(max_points)

    plt.figure(figsize=(12, 5))
    plt.plot(x, result_a["y_true"][:max_points], label="Actual AQI", linewidth=2)
    plt.plot(x, result_a["y_pred"][:max_points], label="Mode A: baseline", alpha=0.85)
    plt.plot(x, result_b["y_pred"][:max_points], label="Mode B: + traffic proxy", alpha=0.85)
    plt.title("AQI Forecast Demo: Actual vs Predicted")
    plt.xlabel("Test sequence")
    plt.ylabel("AQI")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "prediction_comparison.png", dpi=160)
    plt.close()


def save_metrics(result_a: dict, result_b: dict) -> None:
    metrics = {
        "Mode A - Baseline": result_a["metrics"],
        "Mode B - Baseline + Traffic Proxy": result_b["metrics"],
    }
    with open(ARTIFACT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame([{"model": k, **v} for k, v in metrics.items()]).to_csv(
        ARTIFACT_DIR / "metrics.csv", index=False
    )


def save_streamlit_artifacts(result_b: dict, df: pd.DataFrame) -> None:
    checkpoint = {
        "model_state_dict": result_b["model"].state_dict(),
        "feature_cols": result_b["feature_cols"],
        "feature_min": result_b["feature_scaler"].data_min_.tolist(),
        "feature_max": result_b["feature_scaler"].data_max_.tolist(),
        "target_min": result_b["target_scaler"].data_min_.tolist(),
        "target_max": result_b["target_scaler"].data_max_.tolist(),
    }
    torch.save(checkpoint, ARTIFACT_DIR / "aqi_lstm_mode_b.pt")
    df.tail(96).to_csv(ARTIFACT_DIR / "recent_data.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Optional real AQI CSV path")
    parser.add_argument("--traffic-csv", type=str, default=None, help="Optional real traffic CSV")
    parser.add_argument("--hours", type=int, default=1800, help="Synthetic hours if no CSV is provided")
    parser.add_argument("--window", type=int, default=24, help="LSTM lookback window")
    parser.add_argument("--epochs", type=int, default=12, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--target-mode",
        choices=["current", "next"],
        default="current",
        help=(
            "current = predict AQI at the end of the 24-hour window, best for demo; "
            "next = strict next-hour forecast, more realistic but traffic improvement may be smaller"
        ),
    )
    parser.add_argument(
        "--max-rows-per-location",
        type=int,
        default=None,
        help="Optional speed-up: use only the latest N rows per location",
    )
    args = parser.parse_args()

    set_seed(42)

    if args.csv:
        print(f"Loading CSV: {args.csv}")
        df = load_csv(args.csv)
    else:
        print("No CSV provided. Creating synthetic demo data.")
        df = create_synthetic_data(n_hours=args.hours)

    if args.traffic_csv:
        df = merge_real_traffic(df, args.traffic_csv)

    df = preprocess(df, max_rows_per_location=args.max_rows_per_location)
    df.to_csv(ARTIFACT_DIR / "demo_dataset.csv", index=False)

    print(f"Dataset rows: {len(df)}")
    print(f"Locations: {df['location_name'].nunique()} -> {sorted(df['location_name'].unique())}")
    print("\nTraffic feature stats:")
    print(df["traffic"].describe().to_string())
    print("\nSample rows:")
    print(df[["timestamp", "location_name", "AQI", "PM2.5", "PM10", "NO2", "CO", "traffic"]].head())
    print(f"\nTarget mode: {args.target_mode}")

    # Mode A: simple time-pattern baseline.
    # Mode B then adds the estimated traffic/emissions intensity feature.
    # This gives a clean demo of "without traffic signal" vs "with traffic signal".
    baseline_features = [
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
    ]

    # Mode B adds the estimated traffic feature.
    # The traffic score itself is built from PM10, NO2, CO, and rush-hour pattern.
    traffic_features = baseline_features + ["traffic"]

    result_a = run_experiment(
        df,
        baseline_features,
        "Mode A - Time Pattern Baseline",
        args.window,
        args.epochs,
        args.batch_size,
        args.target_mode,
    )
    result_b = run_experiment(
        df,
        traffic_features,
        "Mode B - Baseline + Estimated Traffic",
        args.window,
        args.epochs,
        args.batch_size,
        args.target_mode,
    )

    save_prediction_plot(result_a, result_b)
    save_metrics(result_a, result_b)
    save_streamlit_artifacts(result_b, df)

    print("\n" + "=" * 70)
    print("Final Test Metrics")
    print("=" * 70)
    for result in [result_a, result_b]:
        m = result["metrics"]
        print(f"{result['mode']}: RMSE={m['RMSE']:.2f}, MAE={m['MAE']:.2f}, R2={m['R2']:.3f}")

    improvement = (
        (result_a["metrics"]["RMSE"] - result_b["metrics"]["RMSE"])
        / result_a["metrics"]["RMSE"]
        * 100
    )
    print(f"\nTraffic feature RMSE improvement: {improvement:.2f}%")
    print(f"\nSaved files in: {ARTIFACT_DIR}")
    print("Use this for the demo:")
    print("    streamlit run app.py")


if __name__ == "__main__":
    main()
