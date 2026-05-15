#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Application Streamlit pour la détection de fraude.
Permet de tester l'API ou de charger directement un modèle.
Lancement : streamlit run streamlit_app.py
"""

import streamlit as st
import requests
import numpy as np
import pandas as pd
import joblib
import json
import os

st.set_page_config(page_title="Détection de Fraude", layout="wide")
st.title("🔍 Détection de fraude bancaire")
st.markdown("---")

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
API_URL = "http://localhost:8000/predict"
MODEL_PATH = "outputs/models/lightgbm.pkl"
SCALER_PATH = "outputs/models/scaler.pkl"

# ----------------------------------------------------------------------
# Chargement du modèle local (fallback si API indisponible)
# ----------------------------------------------------------------------
@st.cache_resource
def load_local_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    return None, None

# ----------------------------------------------------------------------
# Interface utilisateur
# ----------------------------------------------------------------------
option = st.radio(
    "Mode de prédiction",
    ["🌐 API (FastAPI)", "💻 Modèle local (LightGBM)"],
    horizontal=True
)

# Saisie des features
st.subheader("📊 Entrez les 30 caractéristiques (V1 à V28, Amount, Time)")
cols = st.columns(5)
features = []
for i in range(30):
    col_idx = i % 5
    val = cols[col_idx].number_input(f"Feature {i+1}", value=0.0, format="%.6f")
    features.append(val)

if st.button("🚀 Prédire", type="primary"):
    if option == "🌐 API (FastAPI)":
        try:
            response = requests.post(API_URL, json={"features": features}, timeout=5)
            if response.status_code == 200:
                result = response.json()
                proba = result.get("fraud_probability", 0)
                pred = result.get("fraud_prediction", 0)
                st.success(f"✅ Prédiction : **Fraude**" if pred == 1 else "✅ Prédiction : **Légitime**")
                st.metric("Probabilité de fraude", f"{proba:.4f}")
            else:
                st.error(f"Erreur API : {response.status_code}")
        except Exception as e:
            st.error(f"Impossible de joindre l'API. Vérifiez qu'elle tourne (docker-compose up).\nErreur : {e}")
            st.info("Passage en mode local...")
            option = "💻 Modèle local (LightGBM)"
            # Refaire la prédiction en local
            model, scaler = load_local_model()
            if model is not None and scaler is not None:
                X = np.array(features).reshape(1, -1)
                X_scaled = scaler.transform(X)
                proba = model.predict_proba(X_scaled)[0, 1]
                pred = int(proba >= 0.5)
                st.success(f"✅ Prédiction : **Fraude**" if pred == 1 else "✅ Prédiction : **Légitime**")
                st.metric("Probabilité de fraude", f"{proba:.4f}")
            else:
                st.error("Modèle local non trouvé. Exécutez d'abord le pipeline.")
    else:
        model, scaler = load_local_model()
        if model is None or scaler is None:
            st.error("Modèle local non disponible. Lancez `python run_pipeline.py --all` d'abord.")
        else:
            X = np.array(features).reshape(1, -1)
            X_scaled = scaler.transform(X)
            proba = model.predict_proba(X_scaled)[0, 1]
            pred = int(proba >= 0.5)
            st.success(f"✅ Prédiction : **Fraude**" if pred == 1 else "✅ Prédiction : **Légitime**")
            st.metric("Probabilité de fraude", f"{proba:.4f}")

st.markdown("---")
st.caption("Projet de détection de fraude bancaire - TOU Idrissa A Martinien")