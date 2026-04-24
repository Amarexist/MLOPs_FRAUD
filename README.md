<div align="center">

# MLOps Fraud Shield

<img src="https://readme-typing-svg.demolab.com?font=Orbitron&weight=700&size=24&duration=2500&pause=800&color=00C2A8&center=true&vCenter=true&repeat=true&width=900&lines=Real-Time+Fraud+Detection+Pipeline;FastAPI+%2B+Kafka+%2B+MLflow+%2B+DVC;Monitor+Drift%2C+Retrain%2C+Deploy+at+Scale" alt="Typing animation" />

<p>
  <img src="https://img.shields.io/badge/Python-3.11-0A6EBD?style=for-the-badge&logo=python&logoColor=white" alt="python" />
  <img src="https://img.shields.io/badge/FastAPI-00C2A8?style=for-the-badge&logo=fastapi&logoColor=white" alt="fastapi" />
  <img src="https://img.shields.io/badge/Kafka-111111?style=for-the-badge&logo=apachekafka&logoColor=white" alt="kafka" />
  <img src="https://img.shields.io/badge/DVC-945DD6?style=for-the-badge&logo=dvc&logoColor=white" alt="dvc" />
  <img src="https://img.shields.io/badge/MLflow-1B2A4A?style=for-the-badge&logo=mlflow&logoColor=white" alt="mlflow" />
  <img src="https://img.shields.io/badge/Kubernetes-2A66F7?style=for-the-badge&logo=kubernetes&logoColor=white" alt="kubernetes" />
</p>

<p>
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0A6EBD,100:00C2A8&height=120&section=header" alt="Header wave" />
</p>

</div>

## Why This Project

This repository delivers a production-ready MLOps workflow for fraud detection with:

- offline training and evaluation
- real-time prediction API
- Kafka-driven stream scoring
- drift monitoring with retraining triggers
- containerized and Kubernetes-ready deployment

It is built to feel like a practical blueprint for fintech-grade model operations, not just a notebook demo.

## Animated Pipeline View

```mermaid
flowchart LR
    A[Raw Transactions] --> B[Ingestion]
    B --> C[Validation]
    C --> D[Preprocess]
    D --> E[Feature Engineering]
    E --> F[Train + Evaluate]
    F --> G[(Model Registry / Artifacts)]
    G --> H[FastAPI Inference]
    H --> I[Kafka Consumer + Live Scoring]
    I --> J[Drift Detection]
    J --> K{Retrain Needed?}
    K -- Yes --> F
    K -- No --> I
```

## Project Highlights

| Capability | What You Get |
|---|---|
| Model Training | End-to-end supervised fraud model training with metrics and threshold artifacts |
| Real-Time API | FastAPI endpoint for low-latency scoring |
| Streaming | Kafka producer/consumer flow for transaction events |
| Data Versioning | DVC pipeline stages from ingest to evaluation |
| Observability | Drift detection with PSI + optional Evidently reporting |
| Deployment | Docker + Kubernetes manifests for service rollout |

## Architecture Map

1. `src/ingestion/ingest.py` downloads raw data into `data/raw`.
2. `src/validation/validate.py` checks schema and optional quality constraints.
3. `src/preprocessing/preprocess.py` cleans and splits train/validation/test data.
4. `src/features/feature_engineering.py` builds model and reference features.
5. `src/training/train.py` trains and persists model artifacts.
6. `src/training/evaluate.py` computes evaluation metrics and threshold details.
7. `api/app.py` exposes online fraud prediction.
8. `src/streaming/producer.py` and `src/streaming/consumer.py` run event simulation.
9. `monitoring/drift_detection.py` tracks distribution drift and reports health.
10. `pipelines/training_pipeline.py` orchestrates retrain logic.

## Quickstart

### 1) Environment Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run Full Training Pipeline

```bash
python -m pipelines.training_pipeline --force-ingest
```

### 3) Launch API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### 4) Test Prediction Endpoint

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "step": 10,
    "type": "TRANSFER",
    "amount": 245000,
    "oldbalanceOrg": 250000,
    "newbalanceOrig": 5000,
    "oldbalanceDest": 1000,
    "newbalanceDest": 246000
  }'
```

## Streaming Demo (Kafka)

```bash
docker compose up -d zookeeper kafka mlflow
docker compose run --rm trainer
docker compose up -d api consumer
docker compose run --rm producer
```

Live outputs append to `monitoring/live_predictions.jsonl`.

## DVC Stages

```bash
dvc repro
```

Pipeline includes:

- `ingest`
- `validate`
- `preprocess`
- `featurize`
- `train`
- `evaluate`

## Monitoring + Smart Retraining

Generate drift report:

```bash
python -m monitoring.drift_detection
```

Retrain only when thresholds indicate degradation:

```bash
python -m pipelines.training_pipeline --retrain-if-needed
```

## Repository Layout

```text
MLOps_fraud/
├── api/
├── config/
├── data/
├── k8s/
├── models/
├── monitoring/
├── pipelines/
├── src/
├── tests/
├── docker-compose.yml
├── Dockerfile
├── dvc.yaml
└── requirements.txt
```

## Deployment Surface

- Dockerized services in `docker-compose.yml`
- Kubernetes manifests in `k8s/`
- CI/CD-ready structure for GitHub Actions + cloud registries

## Dataset Source

- Repository: `https://github.com/Mo-Khalifa96/Transaction-Fraud-Detection`
- CSV: `https://raw.githubusercontent.com/Mo-Khalifa96/Transaction-Fraud-Detection/main/FraudData_sampled.csv`

## Author Goal

Build a modern, scalable fraud defense pipeline where data, models, and operations stay in sync across training, serving, and continuous monitoring.

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:00C2A8,100:0A6EBD&height=120&section=footer" alt="Footer wave" />
</div>
