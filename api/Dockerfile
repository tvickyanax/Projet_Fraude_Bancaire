# ============================================
# Dockerfile pour l'API de détection de fraude
# ============================================
# Construction: docker build -t fraud-api .
# Exécution: docker run -p 8000:8000 fraud-api

FROM python:3.10-slim

# Éviter les buffering pour les logs
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Définir le répertoire de travail
WORKDIR /app

# Installer les dépendances système (minimales)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copier les dépendances Python
COPY requirements.txt .

# Installer les dépendances Python
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code
COPY api/ ./api/
COPY outputs/models/ ./outputs/models/

# Port exposé
EXPOSE 8000

# Variables d'environnement
ENV MODEL_PATH=/app/outputs/models/xgboost.pkl
ENV SCALER_PATH=/app/outputs/models/scaler.pkl
ENV LOG_LEVEL=INFO

# Commande de démarrage
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]