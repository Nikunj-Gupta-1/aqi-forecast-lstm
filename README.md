AQI-Forecast: Predicting Urban Air Quality Using Traffic and Weather Data with LSTM


- Takes a 24-hour time window from the AQI dataset.
- Trains a two-layer LSTM.
- Compares two modes:
  - Mode A: time-pattern baseline.
  - Mode B: time-pattern baseline + estimated traffic/emissions intensity.
- Shows whether adding the traffic/emissions feature improves AQI prediction.
- Runs a small Streamlit app for live demo.

## Files

- train_demo.py: trains both LSTM models and saves outputs.
- fetch_here_traffic.py: optional script to fetch real traffic congestion from HERE.
- app.py: Streamlit app for the live demo.
- requirements.txt: Python packages needed.
- artifacts/: created automatically after training.

## Setup

Open a terminal in this folder:


cd aqi_lstm_demo


Create a virtual environment:


python -m venv venv


Activate it:


source venv/bin/activate


On Windows, use:


venv\Scripts\activate


Install requirements:


pip install -r requirements.txt


## Run training

For the easiest demo with your real processed CSV:


python train_demo.py --csv processed_aqi_data.csv


This uses the actual pollutant columns in your CSV.

For a faster class demo, you can reduce the generated data size:


python train_demo.py --csv processed_aqi_data.csv --max-rows-per-location 6000 --epochs 8


This still trains both LSTM models, but finishes faster.

The default target mode is:


--target-mode current


This means the model predicts the AQI at the end of the 24-hour window. This is best for a clean demo because the estimated traffic/emissions feature is available inside the same window.

If you want strict next-hour forecasting, run:


python train_demo.py --csv processed_aqi_data.csv --target-mode next


The strict next-hour version is more realistic, but the traffic improvement may be smaller because the dataset does not contain actual historical traffic congestion.

After training, check:


ls artifacts


You should see:

- aqi_lstm_mode_b.pt
- demo_dataset.csv
- metrics.csv
- metrics.json
- prediction_comparison.png
- recent_data.csv

## Optional: run with real CSV

If you later download the Kaggle dataset, you can run:


python train_demo.py --csv path/to/your_file.csv


The CSV should have at least:

- timestamp/date column
- AQI column
- PM2.5 column

Weather columns are optional. If missing, the script fills simple default values so that the demo still runs.

## Traffic feature used in this version

For the current working demo, you do not need actual traffic API data.

The script creates an estimated traffic/emissions intensity feature from real columns in your CSV:

- PM2.5
- PM10
- NO2
- CO
- rush-hour timing

The formula is inside add_estimated_traffic() in train_demo.py.

The value is not rounded. It stays as a decimal between 0 and 1.

## use real traffic data

If you want to use actual API-based traffic data later, use fetch_here_traffic.py.

First, create a free HERE developer account and get an API key:


https://developer.here.com/


Set the API key:


export HERE_API_KEY="your_key_here"


For Mumbai, run:


python fetch_here_traffic.py \
  --lat 19.0760 \
  --lon 72.8777 \
  --output artifacts/here_traffic.csv


Then train using this traffic CSV:


python train_demo.py --traffic-csv artifacts/here_traffic.csv


If you have a real AQI CSV also:


python train_demo.py \
  --csv path/to/aqi_dataset.csv \
  --traffic-csv artifacts/here_traffic.csv


The training script will print how many rows used real API traffic and how many rows used fallback proxy traffic.

Important note:

HERE Traffic API gives current traffic flow. If your AQI data is old historical data, the timestamps may not match. In that case, only matching hours use real API traffic, and missing rows use the fallback time-based proxy. For a fully historical dataset, you would need a historical traffic provider such as TomTom Traffic Stats.

## Run Streamlit app

After training:


streamlit run app.py


Streamlit will open a local browser page.


http://localhost:8501


## Simple explanation of the code

In train_demo.py:

- load_csv() reads your actual processed AQI CSV.
- add_estimated_traffic() creates a decimal traffic/emissions feature from PM2.5, PM10, NO2, CO, and rush hour.
- build_sequences() creates 24-hour LSTM windows separately for each city, so Delhi/Faridabad/etc. do not get mixed.
- AQILSTM defines the two-layer LSTM model.
- run_experiment() trains one mode and evaluates it.
- The script runs Mode A and Mode B, then saves the trained Mode B model.

In fetch_here_traffic.py:

- The script calls HERE Traffic API around a latitude-longitude point.
- It extracts road-level jamFactor values.
- It averages them and converts the result into a 0 to 1 traffic score.
- It saves artifacts/here_traffic.csv.

In app.py:

- The trained Mode B model is loaded from artifacts/aqi_lstm_mode_b.pt.
- The app takes the latest 24 hours and predicts future AQI.
- The slider changes the forecast horizon.
- The traffic dropdown lets you demonstrate the effect of low vs rush-hour traffic.
