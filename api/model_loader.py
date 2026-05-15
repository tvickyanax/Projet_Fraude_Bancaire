"""
Chargement du modèle avec cache et fallback
"""

import logging
import joblib
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import time

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Chargeur de modèle avec:
    - Cache en mémoire
    - Fallback si modèle absent
    - Versioning
    """
    
    _instance = None
    _model = None
    _scaler = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self.model_path = None
        self.scaler_path = None
        self.load_time = None
    
    def load_model(self, model_path: str, scaler_path: str) -> bool:
        """
        Charge le modèle et le scaler
        
        Returns:
            bool: True si chargement réussi
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        
        try:
            # Charger le scaler
            logger.info(f"📂 Chargement du scaler: {scaler_path}")
            self._scaler = joblib.load(scaler_path)
            
            # Charger le modèle
            logger.info(f"📂 Chargement du modèle: {model_path}")
            self._model = joblib.load(model_path)
            
            self.load_time = time.time()
            
            logger.info("✅ Modèle et scaler chargés avec succès")
            return True
            
        except FileNotFoundError as e:
            logger.error(f"❌ Fichier non trouvé: {e}")
            logger.warning("⚠️ Utilisation d'un modèle factice pour le fallback")
            self._create_fallback_model()
            return False
            
        except Exception as e:
            logger.error(f"❌ Erreur de chargement: {e}")
            self._create_fallback_model()
            return False
    
    def _create_fallback_model(self):
        """Crée un modèle factice si le vrai modèle n'est pas disponible"""
        from sklearn.ensemble import RandomForestClassifier
        import numpy as np
        
        logger.warning("🏗️ Création d'un modèle factice pour fallback")
        
        # Scaler factice (identité)
        class DummyScaler:
            def transform(self, X):
                return X
            def fit_transform(self, X):
                return X
        
        self._scaler = DummyScaler()
        
        # Modèle factice (Random Forest simple)
        self._model = RandomForestClassifier(n_estimators=10, random_state=42)
        
        # Entraîner sur données factices
        X_dummy = np.random.randn(1000, 30)
        y_dummy = np.zeros(1000)
        y_dummy[:50] = 1  # 5% de fraudes
        self._model.fit(X_dummy, y_dummy)
        
        self.load_time = time.time()
        logger.warning("⚠️ Modèle factice actif - performances non garanties")
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prédiction avec scaling automatique
        
        Args:
            X: Features brutes (non scalées)
        
        Returns:
            (predictions, probabilities)
        """
        if self._model is None:
            raise ValueError("Model not loaded")
        
        # Scaling
        X_scaled = self._scaler.transform(X)
        
        # Prédiction
        predictions = self._model.predict(X_scaled)
        probabilities = self._model.predict_proba(X_scaled)[:, 1]
        
        return predictions, probabilities
    
    def predict_batch(self, X: np.ndarray, batch_size: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prédiction par lots pour éviter les problèmes de mémoire
        """
        if self._model is None:
            raise ValueError("Model not loaded")
        
        n_samples = len(X)
        all_predictions = []
        all_probabilities = []
        
        for i in range(0, n_samples, batch_size):
            batch = X[i:i+batch_size]
            preds, probs = self.predict(batch)
            all_predictions.extend(preds)
            all_probabilities.extend(probs)
        
        return np.array(all_predictions), np.array(all_probabilities)
    
    def is_loaded(self) -> bool:
        """Vérifie si le modèle est chargé"""
        return self._model is not None
    
    @property
    def model(self):
        return self._model
    
    @property
    def scaler(self):
        return self._scaler