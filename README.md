# Weather Temperature Prediction

Temperature forecasting using LSTM neural network.

## About

This project predicts tomorrow's temperature based on the last 20 days of weather data. Built with a Bidirectional LSTM model and deployed as a Flask API.

## Dataset

- 15 years of weather data (2008-2023)
- 5,735 daily observations
- Features: temperature, precipitation, wind speed, solar radiation

## Model

- Bidirectional LSTM (3 layers)
- 100 training epochs
- Input: last 20 temperature values
- Output: predicted temperature

## API

**Run the API:**
```bash
python app1.py
```

**URL:** http://127.0.0.1:5000

**Endpoints:**

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Health check |
| `/predict` | POST | Get temperature prediction |

**Example request:**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"values": [25.1, 26.3, 27.0, 25.8, 24.9, 26.1, 27.5, 28.0, 27.2, 26.8, 25.5, 24.7, 25.9, 26.4, 27.1, 26.9, 25.3, 24.8, 26.0, 27.3]}'
```

**Response:**
```json
{
  "prediction_scaled": 0.72,
  "prediction_real_temp": 27.5
}
```

## Files

```
├── app1.py                      # Flask API
├── weather.ipynb                # Training notebook
├── weather_prediction_model.h5  # Saved model
├── scaler_weather.pkl           # Scaler for normalization
├── Weather Dataset 2008-2023.csv
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
python app1.py
```

## What I Learned

- LSTM for time series forecasting
- Saving and loading Keras models
- Building a Flask API to serve ML predictions
- Data preprocessing with StandardScaler
