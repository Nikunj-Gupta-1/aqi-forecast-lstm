"""
Fetch real traffic congestion data from HERE Traffic API and save it as CSV.

This is optional Trial code for improvement in prediction. The main training code still works without this file.

What this script does:
1. Calls HERE Traffic API for a small bounding box around one location.
2. Reads the road-level jamFactor values.
3. Converts the average jamFactor, which is usually 0 to 10, into a 0 to 1
   traffic score.
4. Saves a CSV that can be passed into train_demo.py.


Example:
    export HERE_API_KEY="your_key_here"

    python fetch_here_traffic.py \
        --lat 19.0760 \
        --lon 72.8777 \
        --output artifacts/here_traffic.csv

Then train Mode B using this real traffic CSV:
    python train_demo.py --traffic-csv artifacts/here_traffic.csv

Important:
    HERE Traffic API gives current traffic flow, not historical traffic for every
    old AQI timestamp. If your AQI dataset is historical, only matching/current
    rows will use real traffic; missing hours will use the time-based proxy.
    This is also why this is not used for demo
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


def make_bbox(lat: float, lon: float, delta: float = 0.02) -> str:
    """
    HERE bbox format:
        west,south,east,north

    delta=0.02 is roughly a few km around the point.
    """
    west = lon - delta
    south = lat - delta
    east = lon + delta
    north = lat + delta
    return f"{west},{south},{east},{north}"


def extract_jam_factors(payload: dict) -> list[float]:
    """
    Extract currentFlow.jamFactor from HERE response.

    The response normally contains:
        results -> currentFlow -> jamFactor
    """
    jam_factors = []

    for item in payload.get("results", []):
        current_flow = item.get("currentFlow", {})
        jam = current_flow.get("jamFactor")
        if jam is not None:
            jam_factors.append(float(jam))

    return jam_factors


def fetch_here_traffic(api_key: str, lat: float, lon: float, delta: float = 0.02) -> dict:
    url = "https://data.traffic.hereapi.com/v7/flow"
    params = {
        "in": f"bbox:{make_bbox(lat, lon, delta)}",
        "locationReferencing": "shape",
        "apiKey": api_key,
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lat", type=float, required=True, help="AQI station latitude")
    parser.add_argument("--lon", type=float, required=True, help="AQI station longitude")
    parser.add_argument("--delta", type=float, default=0.02, help="Bounding box size around station")
    parser.add_argument("--output", type=str, default="artifacts/here_traffic.csv")
    parser.add_argument("--api-key", type=str, default=None, help="HERE API key. Prefer env var HERE_API_KEY.")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("HERE_API_KEY")
    if not api_key:
        raise SystemExit(
            "Missing HERE API key. Set it using:\n"
            "    export HERE_API_KEY='your_key_here'\n"
            "or pass:\n"
            "    --api-key your_key_here"
        )

    payload = fetch_here_traffic(api_key, args.lat, args.lon, args.delta)
    jam_factors = extract_jam_factors(payload)

    if not jam_factors:
        raise SystemExit("No jamFactor values found. Try increasing --delta or checking the location.")

    avg_jam = sum(jam_factors) / len(jam_factors)
    traffic_score = max(0.0, min(1.0, avg_jam / 10.0))

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    out = pd.DataFrame(
        [
            {
                "timestamp": now.isoformat(),
                "lat": args.lat,
                "lon": args.lon,
                "road_segments": len(jam_factors),
                "avg_jam_factor": avg_jam,
                "traffic": traffic_score,
                "source": "HERE Traffic API",
            }
        ]
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        old = pd.read_csv(output_path)
        out = pd.concat([old, out], ignore_index=True)
        out = out.drop_duplicates(subset=["timestamp", "lat", "lon"], keep="last")

    out.to_csv(output_path, index=False)

    print(f"Saved traffic data to: {output_path}")
    print(f"Road segments used: {len(jam_factors)}")
    print(f"Average HERE jamFactor: {avg_jam:.2f} / 10")
    print(f"Traffic score used by LSTM: {traffic_score:.3f}")


if __name__ == "__main__":
    main()
