# Project Specification

## Goal

Build a modular image classification system for Bike, Car, Juggernaut, Minibus, Pickup, and Truck using the supplied dataset and genuinely trained CNN models.

## Completed phases

- **Project setup:** Python, FastAPI, React/Vite/TypeScript, configuration, logging, and development instructions.
- **Dataset preparation:** recursive inspection, cleaning reports, reproducible stratified manifests, shared image preprocessing, and train-only augmentation.
- **Custom CNN:** configurable from-scratch training with validation checkpoints and saved Keras artifacts.
- **Transfer learning and evaluation:** ImageNet MobileNetV2 fine-tuning, actual held-out test metrics and confusion matrices, model comparison, selected-model configuration, and shared inference engine.
- **Backend:** FastAPI model integration, SQLite prediction history, batch/single prediction, metrics, history search, confidence distribution, and database-derived analytics.
- **Frontend integration:** responsive dashboard, single/batch inference, history, analytics and evaluation pages connected to the API, with light/dark themes.

## Architecture

- `ml/`: preprocessing, models, training, evaluation, inference, and ML configuration.
- `backend/app/`: API routes, shared settings/logging, database, response schemas, and services.
- `frontend/`: React, TypeScript, Vite, Tailwind CSS, Axios, React Router, and Recharts dashboard pages.
- `dataset/`: raw, processed, and split manifests; large data contents are ignored by Git.
- `artifacts/`: trained models and evaluation outputs; generated artifacts are ignored by Git.
- `scripts/`, `tests/`, `docs/`: utilities, checks, and project documentation.

## Runtime configuration

Backend configuration is centralized in `backend/app/core/config.py` and loaded from environment variables or root `.env`. The API defaults to `/api`, reads the selected-model and evaluation-report paths from configuration, and stores history in `artifacts/predictions.sqlite3`. Logging is configured in `backend/app/core/logging.py`.

## API

- `GET /api/health`: backend, database, and model availability.
- `GET /api/model/info` and `GET /api/model/metrics`: active model metadata and saved measured metrics.
- `POST /api/predict` and `POST /api/predict/batch`: actual model predictions.
- `GET /api/predictions` and `GET /api/predictions/{id}`: persistent history.
- `GET /api/analytics/overview` and `GET /api/analytics/trends`: statistics calculated from database records.

## Integrity

No hardcoded predictions, model metrics, or analytics are used. The backend calls the shared ML inference engine, stores successful outputs with related class-probability rows, and derives analytics from SQLite. Training and validation remain separate from the held-out test manifest.

## Technology

Python 3.10 baseline; TensorFlow/Keras, FastAPI, Pydantic, SQLAlchemy, SQLite, Pillow, NumPy, and the existing ML dependencies. The frontend uses React, Vite, TypeScript, Tailwind, Axios, React Router, and Recharts.
