# Weather Temperature Prediction

Prédiction de température avec un modèle LSTM (Deep Learning).

## About

Ce projet utilise un réseau de neurones LSTM bidirectionnel pour prédire la température du lendemain à partir des 20 derniers jours.

## Dataset

- 15 ans de données météo (2008-2023)
- 5,735 jours d'observations
- Features: température, précipitations, vent, radiation solaire

## Model

- LSTM Bidirectionnel (3 couches)
- 100 epochs d'entraînement
- Input: 20 dernières températures
- Output: température prédite

## API Flask

L'API permet de faire des prédictions via HTTP.

**Lancer l'API:**
```bash
python app1.py
```

**URL:** http://127.0.0.1:5000

**Endpoints:**

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Vérifier que l'API fonctionne |
| `/predict` | POST | Prédire la température |

**Exemple de requête:**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"values": [25.1, 26.3, 27.0, 25.8, 24.9, 26.1, 27.5, 28.0, 27.2, 26.8, 25.5, 24.7, 25.9, 26.4, 27.1, 26.9, 25.3, 24.8, 26.0, 27.3]}'
```

**Réponse:**
```json
{
  "prediction_scaled": 0.72,
  "prediction_real_temp": 27.5
}
```

## Files

```
deep learning projet/
├── app1.py                      # API Flask
├── weather.ipynb                # Notebook d'entraînement
├── weather_prediction_model.h5  # Modèle sauvegardé
├── scaler_weather.pkl           # Scaler pour normalisation
├── Weather Dataset 2008-2023.csv
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python app1.py
```

## What I Learned

- LSTM pour les séries temporelles
- Sauvegarder et charger un modèle Keras
- Créer une API Flask pour servir un modèle ML
- Preprocessing avec StandardScaler
