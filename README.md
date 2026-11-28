# IoT Temperature Forecasting with LSTM

Real-time temperature forecasting from an **ESP32 + DHT11** sensor node. Readings are stored in **AWS DynamoDB**, and a **Streamlit** dashboard uses a trained **LSTM** model to forecast the temperature **10 minutes ahead**.

> Team project. This repository contains the prediction dashboard and the trained model.

## How it works

```
ESP32 + DHT11  ->  AWS DynamoDB  ->  Streamlit app (Boto3)  ->  LSTM  ->  10-minute forecast
   (sensor)        (cloud storage)     (data cleaning, scaling)  (Keras)     + live chart
```

1. The ESP32 sends DHT11 temperature readings to a DynamoDB table (`ESP32_DHT11_Data`, region `eu-north-1`).
2. The app reads the table with Boto3, converts values to numeric, drops invalid and outlier readings (temperature <= 15 C), and sorts by timestamp.
3. The latest 10 readings are scaled with `MinMaxScaler` and fed to the model as one window of shape `(1, 10, 1)`.
4. The model's output is converted back to degrees Celsius and shown next to the current temperature, with a simple recommendation and a chart of the last 20 readings.

## Model

| Item | Value |
|---|---|
| Task | Univariate time-series regression (temperature only) |
| Input | Sliding window of 10 timesteps, 1 feature |
| Architecture | LSTM(50, return sequences) -> Dropout(0.2) -> LSTM(50) -> Dropout(0.2) -> Dense(1) |
| Loss / optimizer | Mean squared error / Adam (learning rate 0.001) |
| Framework | TensorFlow / Keras 3 (`my_model.keras`) |

## Run locally

```bash
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (do not commit this file):

```toml
aws_access_key_id = "YOUR_KEY"
aws_secret_access_key = "YOUR_SECRET"
```

The app expects a DynamoDB table named `ESP32_DHT11_Data` in `eu-north-1`, with numeric attributes `temperature` and `timestamp`. Then start the dashboard:

```bash
streamlit run app.py
```

The dashboard needs at least 10 valid readings before it shows a forecast.

## Known limitations

- **No evaluation results yet.** The original training data was stored in DynamoDB and is no longer available, so MAE/RMSE against a baseline are not reported. An evaluation notebook is planned.
- **Scaler is refitted at inference time.** `MinMaxScaler` is fitted on the data currently in the table instead of reusing the scaler from training, so the scale can drift as new data arrives. Saving the training scaler with `joblib` is the planned fix.
- **Table scan is not paginated.** `scan()` returns at most 1 MB per call, so large tables are only partly read. Pagination or a time-range query is needed.
- **Single feature.** Humidity and other signals are not used.
- **Recommendations are rule-based.** The messages on the dashboard use fixed temperature thresholds, not a learned model.
- The ESP32 firmware is not part of this repository.

## Roadmap

- [ ] Evaluation notebook: time-based train/test split, naive baseline vs LSTM, MAE/RMSE, forecast-vs-actual plot
- [ ] Persist and load the training scaler
- [ ] Paginated DynamoDB reads
- [ ] Add humidity as a second input feature
- [ ] Add the ESP32 firmware and wiring notes
