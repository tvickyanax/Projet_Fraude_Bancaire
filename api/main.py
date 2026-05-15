"""
API FastAPI pour la détection de fraude
"""

import time
import logging
from datetime import datetime
from typing import List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from api.config import (
    API_TITLE, API_VERSION, API_DESCRIPTION,
    MODEL_PATH, SCALER_PATH, PREDICTIONS_LOG_FILE,
    ALERT_THRESHOLD_FRAUD_RATE, ALERT_THRESHOLD_LATENCY_MS
)
from api.schemas import (
    Transaction, TransactionBatch, 
    PredictionResponse, BatchPredictionResponse,
    HealthResponse, MetricsResponse
)
from api.model_loader import ModelLoader

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Métriques globales
class MetricsCollector:
    def __init__(self):
        self.total_requests = 0
        self.total_predictions = 0
        self.latencies = []
        self.start_time = time.time()
        self.fraud_predictions = 0
    
    def record(self, latency_ms: float, is_fraud: bool = False):
        self.total_requests += 1
        self.total_predictions += 1
        self.latencies.append(latency_ms)
        if is_fraud:
            self.fraud_predictions += 1
    
    def get_metrics(self):
        latencies = self.latencies[-1000:]  # Dernières 1000 requêtes
        if not latencies:
            return {}
        
        import numpy as np
        return {
            'total_requests': self.total_requests,
            'total_predictions': self.total_predictions,
            'avg_latency_ms': float(np.mean(latencies)),
            'p50_latency_ms': float(np.percentile(latencies, 50)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'requests_per_second': self.total_requests / (time.time() - self.start_time),
            'fraud_rate_predicted': self.fraud_predictions / self.total_predictions if self.total_predictions > 0 else 0
        }
    
    def check_alerts(self):
        """Vérifie les seuils d'alerte"""
        metrics = self.get_metrics()
        alerts = []
        
        if metrics.get('fraud_rate_predicted', 0) > ALERT_THRESHOLD_FRAUD_RATE:
            alerts.append(f"⚠️ Taux de fraude élevé: {metrics['fraud_rate_predicted']:.2%}")
        
        if metrics.get('p95_latency_ms', 0) > ALERT_THRESHOLD_LATENCY_MS:
            alerts.append(f"⚠️ Latence élevée: P95={metrics['p95_latency_ms']:.1f}ms")
        
        return alerts

metrics_collector = MetricsCollector()
model_loader = ModelLoader()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestion du cycle de vie de l'API"""
    # Démarrage
    logger.info("🚀 Démarrage de l'API Fraud Detection")
    model_loader.load_model(MODEL_PATH, SCALER_PATH)
    yield
    # Arrêt
    logger.info("🛑 Arrêt de l'API")


# Création de l'application FastAPI
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    lifespan=lifespan
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/", tags=["Health"])
async def root():
    """Endpoint racine"""
    return {
        "message": "Fraud Detection API",
        "version": API_VERSION,
        "status": "running"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Vérifie l'état de l'API et du modèle"""
    return HealthResponse(
        status="healthy" if model_loader.is_loaded() else "degraded",
        model_loaded=model_loader.is_loaded(),
        scaler_loaded=model_loader._scaler is not None,
        version=API_VERSION,
        uptime_seconds=time.time() - metrics_collector.start_time,
        total_predictions=metrics_collector.total_predictions
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def get_metrics():
    """Retourne les métriques de performance"""
    metrics = metrics_collector.get_metrics()
    alerts = metrics_collector.check_alerts()
    
    if alerts:
        for alert in alerts:
            logger.warning(alert)
    
    return MetricsResponse(**metrics)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(transaction: Transaction):
    """
    Prédiction en temps réel pour une transaction
    """
    start_time = time.time()
    
    if not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prédiction
        X = transaction.to_array()
        prediction, probability = model_loader.predict(X)
        
        is_fraud = bool(prediction[0])
        prob = float(probability[0])
        
        # Niveau de confiance
        if prob > 0.9:
            confidence = "high"
        elif prob > 0.7:
            confidence = "medium"
        else:
            confidence = "low"
        
        # Métriques
        latency_ms = (time.time() - start_time) * 1000
        metrics_collector.record(latency_ms, is_fraud)
        
        # Log (optionnel)
        import json
        with open(PREDICTIONS_LOG_FILE, "a") as f:
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "is_fraud": is_fraud,
                "probability": prob,
                "latency_ms": latency_ms
            }
            f.write(json.dumps(log_entry) + "\n")
        
        return PredictionResponse(
            is_fraud=is_fraud,
            probability=prob,
            confidence=confidence,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Erreur de prédiction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(batch: TransactionBatch):
    """
    Prédiction par lot pour plusieurs transactions
    """
    start_time = time.time()
    
    if not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        X = batch.to_array()
        predictions, probabilities = model_loader.predict_batch(X)
        
        responses = []
        n_frauds = 0
        
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            is_fraud = bool(pred)
            if is_fraud:
                n_frauds += 1
            
            if prob > 0.9:
                confidence = "high"
            elif prob > 0.7:
                confidence = "medium"
            else:
                confidence = "low"
            
            responses.append(PredictionResponse(
                transaction_id=i,
                is_fraud=is_fraud,
                probability=float(prob),
                confidence=confidence,
                timestamp=datetime.now().isoformat()
            ))
        
        processing_time_ms = (time.time() - start_time) * 1000
        
        # Métriques
        metrics_collector.record(processing_time_ms)
        
        return BatchPredictionResponse(
            predictions=responses,
            n_transactions=len(batch.transactions),
            n_frauds_predicted=n_frauds,
            fraud_rate=n_frauds / len(batch.transactions),
            processing_time_ms=processing_time_ms
        )
        
    except Exception as e:
        logger.error(f"Erreur de prédiction batch: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/explain", tags=["Explainability"])
async def explain(transaction: Transaction):
    """
    Prédiction avec explication (SHAP)
    Nécessite SHAP installé
    """
    try:
        import shap
        
        X = transaction.to_array()
        prediction, probability = model_loader.predict(X)
        
        # Calcul SHAP (simplifié)
        explainer = shap.TreeExplainer(model_loader.model)
        shap_values = explainer.shap_values(X)
        
        # Trouver les features les plus importantes
        feature_names = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
        abs_shap = np.abs(shap_values[0] if isinstance(shap_values, list) else shap_values)
        
        top_indices = np.argsort(abs_shap)[-5:][::-1]
        top_features = [
            {"feature": feature_names[i], "importance": float(abs_shap[i])}
            for i in top_indices
        ]
        
        return {
            "is_fraud": bool(prediction[0]),
            "probability": float(probability[0]),
            "top_features": top_features,
            "explanation": "Prédiction basée sur XGBoost avec SHAP values"
        }
        
    except ImportError:
        raise HTTPException(status_code=501, detail="SHAP not installed")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/alerts", tags=["Monitoring"])
async def get_alerts():
    """Retourne les alertes actives"""
    return {"alerts": metrics_collector.check_alerts()}


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

def main():
    """Lance le serveur Uvicorn"""
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    main()