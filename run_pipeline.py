#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline principal du projet de détection de fraude.
Usage:
    python run_pipeline.py --all                # Exécute toutes les phases
    python run_pipeline.py --phase 1            # Phase 1 seulement
    python run_pipeline.py --phase 2 --no-cache # Force re-exécution phase 2
    python run_pipeline.py --help
"""

import argparse
import logging
import sys
import os
from pathlib import Path

# Configuration des logs
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("pipeline")

# Ajout du chemin racine pour les imports
sys.path.append('.')

# Import des modules internes (vos classes)
from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.data.visualizer import DataVisualizer
from src.models.logistic_regression import LogisticRegressionModel
from src.models.random_forest_model import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.deep_learning.auto_trainer import MLPAutoTrainer
from src.models.model_comparator import ModelComparator
from src.unsupervised.isolation_forest import IsolationForestDetector
from src.unsupervised.autoencoder_anomaly import AutoencoderAnomalyDetector
from src.optimization.optuna_optimizer import OptunaOptimizer  # si existant

# ----------------------------------------------------------------------
# Gestion du cache
# ----------------------------------------------------------------------
def save_cache(obj, path):
    """Sauvegarde un objet (modèle, métriques, etc.) dans un fichier."""
    import joblib
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith('.json'):
        with open(path, 'w') as f:
            json.dump(obj, f, indent=2)
    else:
        joblib.dump(obj, path)
    logger.info(f"Cache sauvegardé : {path}")

def load_cache(path, default=None):
    """Charge un objet depuis le cache. Retourne default si non trouvé."""
    import joblib
    import json
    if not os.path.exists(path):
        return default
    if path.endswith('.json'):
        with open(path, 'r') as f:
            return json.load(f)
    else:
        return joblib.load(path)

# ----------------------------------------------------------------------
# Phase 1 : Exploration et prétraitement
# ----------------------------------------------------------------------
def run_phase1(force=False):
    cache_path = "outputs/data/processed_data.pkl"
    if not force and os.path.exists(cache_path):
        logger.info("Phase 1 : chargement depuis cache")
        return load_cache(cache_path)

    logger.info("Phase 1 : exécution...")
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from imblearn.over_sampling import SMOTE

    # Chargement
    loader = DataLoader(data_path="cache/creditcard.parquet")
    df = loader.load()
    logger.info(f"Dataset chargé : {df.shape}")

    # Visualisations
    viz = DataVisualizer(df, output_dir="outputs/figures")
    viz.plot_class_balance()
    viz.plot_correlation_matrix()
    viz.plot_feature_distributions(cols=['V1', 'V2', 'V3', 'Amount', 'Time'])
    viz.plot_outliers()

    # Séparation features/cible
    X = df.drop('Class', axis=1)
    y = df['Class']

    # Train/val/test stratifié
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, random_state=42, test_size=0.2
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, stratify=y_train, random_state=42, test_size=0.25
    )

    # Normalisation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # SMOTE (rééquilibrage)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    logger.info(f"Après SMOTE : {y_train_res.mean():.4f} de fraudes")

    # Sauvegarde
    data = {
        'X_train': X_train_res,
        'X_val': X_val_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train_res,
        'y_val': y_val,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': list(X.columns)
    }
    save_cache(data, cache_path)
    # Sauvegarde séparée du scaler pour l'API
    import joblib
    joblib.dump(scaler, "outputs/models/scaler.pkl")
    return data

# ----------------------------------------------------------------------
# Phase 2 : Modèles supervisés
# ----------------------------------------------------------------------
def run_phase2(data, force=False):
    cache_comparator = "outputs/reports/model_comparison.csv"
    if not force and os.path.exists(cache_comparator):
        logger.info("Phase 2 : chargement depuis cache")
        comparator = ModelComparator(output_dir="outputs")
        return comparator

    logger.info("Phase 2 : entraînement des modèles...")
    comparator = ModelComparator(output_dir="outputs")

    # Logistic Regression
    lr = LogisticRegressionModel()
    lr_metrics, lr_time = lr.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        data['X_test'], data['y_test']
    )
    comparator.add_model("Logistic Regression", lr.model, lr_metrics, lr_time)
    save_cache(lr.model, "outputs/models/logistic_regression.pkl")

    # Random Forest
    rf = RandomForestModel()
    rf_metrics, rf_time = rf.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        data['X_test'], data['y_test']
    )
    comparator.add_model("Random Forest", rf.model, rf_metrics, rf_time)
    save_cache(rf.model, "outputs/models/random_forest.pkl")

    # XGBoost
    xgb = XGBoostModel()
    xgb_metrics, xgb_time = xgb.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        data['X_test'], data['y_test']
    )
    comparator.add_model("XGBoost", xgb.model, xgb_metrics, xgb_time)
    save_cache(xgb.model, "outputs/models/xgboost.pkl")

    # LightGBM
    lgb = LightGBMModel()
    lgb_metrics, lgb_time = lgb.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        data['X_test'], data['y_test']
    )
    comparator.add_model("LightGBM", lgb.model, lgb_metrics, lgb_time)
    save_cache(lgb.model, "outputs/models/lightgbm.pkl")

    comparator.save_comparison_table()
    comparator.plot_comparison()
    return comparator

# ----------------------------------------------------------------------
# Phase 3 : Deep Learning (MLP)
# ----------------------------------------------------------------------
def run_phase3(data, force=False):
    cache_model = "outputs/models/mlp_fraud.h5"
    cache_metrics = "outputs/reports/mlp_metrics.json"
    if not force and os.path.exists(cache_model):
        logger.info("Phase 3 : chargement du MLP depuis cache")
        import tensorflow as tf
        model = tf.keras.models.load_model(cache_model)
        with open(cache_metrics, 'r') as f:
            metrics = json.load(f)
        return model, metrics

    logger.info("Phase 3 : optimisation et entraînement du MLP...")
    from src.models.deep_learning.auto_trainer import MLPAutoTrainer
    from src.models.deep_learning.mlp_builder import MLPBuilder
    import json
    import tensorflow as tf

    trainer = MLPAutoTrainer(input_dim=data['X_train'].shape[1])
    best_params = trainer.optimize(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        n_trials=20
    )
    logger.info(f"Meilleurs hyperparamètres : {best_params}")

    mlp = MLPBuilder(input_dim=data['X_train'].shape[1], **best_params)
    history = mlp.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        epochs=100, patience=10
    )
    metrics = mlp.evaluate(data['X_test'], data['y_test'])
    mlp.model.save(cache_model)
    with open(cache_metrics, 'w') as f:
        json.dump(metrics, f)
    logger.info(f"MLP - PR-AUC: {metrics.get('pr_auc', 0):.4f}")
    return mlp.model, metrics

# ----------------------------------------------------------------------
# Phase 4 : Optimisation (Optionnel)
# ----------------------------------------------------------------------
def run_phase4(data, force=False):
    cache_opt = "outputs/reports/optuna_best_params.json"
    if not force and os.path.exists(cache_opt):
        logger.info("Phase 4 : chargement des paramètres optimisés depuis cache")
        with open(cache_opt, 'r') as f:
            return json.load(f)

    logger.info("Phase 4 : optimisation d'XGBoost avec Optuna")
    from src.optimization.optuna_optimizer import OptunaOptimizer
    optimizer = OptunaOptimizer(model_type='xgboost')
    best_params = optimizer.optimize(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        n_trials=30
    )
    with open(cache_opt, 'w') as f:
        json.dump(best_params, f, indent=2)
    return best_params

# ----------------------------------------------------------------------
# Phase 5 : Non supervisé
# ----------------------------------------------------------------------
def run_phase5(data, force=False):
    cache_metrics = "outputs/reports/unsupervised_metrics.json"
    if not force and os.path.exists(cache_metrics):
        logger.info("Phase 5 : chargement des métriques depuis cache")
        with open(cache_metrics, 'r') as f:
            return json.load(f)

    logger.info("Phase 5 : Isolation Forest et Autoencodeur")
    # Isolation Forest
    iso = IsolationForestDetector(contamination='auto', random_state=42)
    iso.fit(data['X_train'])
    if_preds = iso.predict(data['X_test'])
    if_metrics = iso.evaluate(data['y_test'], if_preds)
    save_cache(iso.model, "outputs/models/isolation_forest.pkl")

    # Autoencodeur
    ae = AutoencoderAnomalyDetector(input_dim=data['X_train'].shape[1])
    ae.fit(data['X_train'], epochs=50, batch_size=64)
    ae_scores = ae.predict_anomaly_score(data['X_test'])
    ae_metrics = ae.evaluate(data['y_test'], ae_scores)
    ae.model.save("outputs/models/autoencoder.h5")

    metrics = {'isolation_forest': if_metrics, 'autoencoder': ae_metrics}
    with open(cache_metrics, 'w') as f:
        json.dump(metrics, f, indent=2)
    return metrics

# ----------------------------------------------------------------------
# Phase 6 : Industrialisation (API déjà prête)
# ----------------------------------------------------------------------
def run_phase6():
    logger.info("Phase 6 : L'API est prête. Pour la lancer :")
    logger.info("  docker-compose up --build")
    logger.info("  ou uvicorn api.main:app --reload")
    return True

# ----------------------------------------------------------------------
# Main : gestion des arguments
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Pipeline de détection de fraude")
    parser.add_argument('--all', action='store_true', help='Exécuter toutes les phases')
    parser.add_argument('--phase', type=int, choices=[1,2,3,4,5,6], help='Phase à exécuter')
    parser.add_argument('--no-cache', action='store_true', help='Ignorer le cache et forcer le recalcul')
    args = parser.parse_args()

    if not args.all and args.phase is None:
        parser.print_help()
        sys.exit(1)

    data = None
    if args.all or args.phase == 1:
        data = run_phase1(force=args.no_cache)
    if args.all or args.phase == 2:
        if data is None:
            data = run_phase1(force=False)  # charge depuis cache
        run_phase2(data, force=args.no_cache)
    if args.all or args.phase == 3:
        if data is None:
            data = run_phase1(force=False)
        run_phase3(data, force=args.no_cache)
    if args.all or args.phase == 4:
        if data is None:
            data = run_phase1(force=False)
        run_phase4(data, force=args.no_cache)
    if args.all or args.phase == 5:
        if data is None:
            data = run_phase1(force=False)
        run_phase5(data, force=args.no_cache)
    if args.all or args.phase == 6:
        run_phase6()

    logger.info("Pipeline terminé.")

if __name__ == "__main__":
    main()