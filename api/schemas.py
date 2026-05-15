"""
Schémas Pydantic pour validation des données API
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional
import numpy as np


class Transaction(BaseModel):
    """
    Une transaction bancaire à analyser
    Features: V1 à V28 (PCA), Amount, Time
    """
    V1: float = Field(..., description="Composante PCA 1")
    V2: float = Field(..., description="Composante PCA 2")
    V3: float = Field(..., description="Composante PCA 3")
    V4: float = Field(..., description="Composante PCA 4")
    V5: float = Field(..., description="Composante PCA 5")
    V6: float = Field(..., description="Composante PCA 6")
    V7: float = Field(..., description="Composante PCA 7")
    V8: float = Field(..., description="Composante PCA 8")
    V9: float = Field(..., description="Composante PCA 9")
    V10: float = Field(..., description="Composante PCA 10")
    V11: float = Field(..., description="Composante PCA 11")
    V12: float = Field(..., description="Composante PCA 12")
    V13: float = Field(..., description="Composante PCA 13")
    V14: float = Field(..., description="Composante PCA 14")
    V15: float = Field(..., description="Composante PCA 15")
    V16: float = Field(..., description="Composante PCA 16")
    V17: float = Field(..., description="Composante PCA 17")
    V18: float = Field(..., description="Composante PCA 18")
    V19: float = Field(..., description="Composante PCA 19")
    V20: float = Field(..., description="Composante PCA 20")
    V21: float = Field(..., description="Composante PCA 21")
    V22: float = Field(..., description="Composante PCA 22")
    V23: float = Field(..., description="Composante PCA 23")
    V24: float = Field(..., description="Composante PCA 24")
    V25: float = Field(..., description="Composante PCA 25")
    V26: float = Field(..., description="Composante PCA 26")
    V27: float = Field(..., description="Composante PCA 27")
    V28: float = Field(..., description="Composante PCA 28")
    Amount: float = Field(..., description="Montant de la transaction", ge=0)
    Time: float = Field(..., description="Temps écoulé depuis première transaction", ge=0)
    
    @validator('Amount')
    def amount_positive(cls, v):
        if v < 0:
            raise ValueError('Amount must be positive')
        return v
    
    def to_array(self) -> np.ndarray:
        """Convertit la transaction en tableau numpy pour le modèle"""
        features = [
            self.V1, self.V2, self.V3, self.V4, self.V5,
            self.V6, self.V7, self.V8, self.V9, self.V10,
            self.V11, self.V12, self.V13, self.V14, self.V15,
            self.V16, self.V17, self.V18, self.V19, self.V20,
            self.V21, self.V22, self.V23, self.V24, self.V25,
            self.V26, self.V27, self.V28, self.Amount, self.Time
        ]
        return np.array(features).reshape(1, -1)


class TransactionBatch(BaseModel):
    """Lot de transactions pour prédiction batch"""
    transactions: List[Transaction] = Field(..., max_items=1000, description="Liste des transactions")
    
    def to_array(self) -> np.ndarray:
        """Convertit le batch en tableau numpy"""
        return np.vstack([t.to_array() for t in self.transactions])


class PredictionResponse(BaseModel):
    """Réponse de prédiction pour une transaction"""
    transaction_id: Optional[int] = None
    is_fraud: bool = Field(..., description="True si transaction frauduleuse")
    probability: float = Field(..., description="Probabilité de fraude (0-1)", ge=0, le=1)
    confidence: str = Field(..., description="Niveau de confiance: low, medium, high")
    timestamp: str = Field(..., description="Horodatage de la prédiction")


class BatchPredictionResponse(BaseModel):
    """Réponse pour un lot de transactions"""
    predictions: List[PredictionResponse]
    n_transactions: int
    n_frauds_predicted: int
    fraud_rate: float
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Réponse de health check"""
    status: str
    model_loaded: bool
    scaler_loaded: bool
    version: str
    uptime_seconds: float
    total_predictions: int


class MetricsResponse(BaseModel):
    """Métriques de performance de l'API"""
    total_requests: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    requests_per_second: float
    fraud_rate_predicted: float