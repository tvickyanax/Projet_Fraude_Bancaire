"""
Configuration de l'API
"""

import os
from pathlib import Path

# Chemins
BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "outputs/models/xgboost.pkl"))
SCALER_PATH = os.environ.get("SCALER_PATH", str(BASE_DIR / "outputs/models/scaler.pkl"))

# API Configuration
API_TITLE = "Fraud Detection API"
API_VERSION = "1.0.0"
API_DESCRIPTION = """
API de détection de fraude bancaire.

## Fonctionnalités
- Prédiction en temps réel (fraude / non fraude)
- Batch prediction pour lots de transactions
- Monitoring des performances
- Health check

## Modèle utilisé
Modèle XGBoost optimisé avec Optuna, entraîné sur le dataset Credit Card Fraud Detection.
"""

# Performance
REQUEST_TIMEOUT = 5  # secondes
MAX_BATCH_SIZE = 1000

# Monitoring
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
SAVE_PREDICTIONS = os.environ.get("SAVE_PREDICTIONS", "true").lower() == "true"
PREDICTIONS_LOG_FILE = BASE_DIR / "outputs/logs/predictions.log"

# Seuils d'alerte
ALERT_THRESHOLD_FRAUD_RATE = 0.10  # 10% de fraudes prédites = alerte concept drift
ALERT_THRESHOLD_LATENCY_MS = 100   # 100ms max par requête