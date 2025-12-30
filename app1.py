from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
import joblib
import json
model = tf.keras.models.load_model("weather_prediction_model.h5")
scaler = joblib.load("scaler_weather.pkl")
app = Flask(__name__)
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "API LSTM Weather Prediction is running!"})
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "values" not in data:
        return jsonify({"error": "Envoyez les valeurs sous format : {'values': [...] }"}), 400
    values = np.array(data["values"]).reshape(-1,1)
    values_scaled = scaler.transform(values)
    if len(values_scaled) < 20:
        return jsonify({"error": "Vous devez envoyer au moins 20 valeurs"}), 400
    X = values_scaled[-20:].reshape(1,20,1)
    prediction_scaled = model.predict(X)[0][0]
    prediction = scaler.inverse_transform([[prediction_scaled]])[0][0]
    return jsonify({
        "prediction_scaled": float(prediction_scaled),
        "prediction_real_temp": float(prediction)
    })
if __name__ == "__main__":
    app.run(debug=True)







