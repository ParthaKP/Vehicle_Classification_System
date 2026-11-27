# FastAPI backend

The API calls the selected trained model through `ml.inference.prediction_engine.PredictionEngine`; it does not duplicate image preprocessing or classification. Successful results and per-class probabilities are stored in related SQLite tables.

## Configuration and startup

Set root `.env` values from `.env.example`. `SELECTED_MODEL_CONFIG` and `EVALUATION_REPORT` identify generated ML artifacts. SQLite defaults to `artifacts/predictions.sqlite3`; relative database paths resolve from the repository root. Upload size and batch count are configurable.

    .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload

OpenAPI docs are at `/docs`; routes use the `/api` prefix.

## Routes

- `GET /api/health`: API, database, and model readiness.
- `GET /api/model/info`: active model, class mapping, and input shape.
- `GET /api/model/metrics`: active model test metrics plus the saved CNN/MobileNetV2 comparison.
- `POST /api/predict`: multipart field `file`; predicts and persists one image.
- `POST /api/predict/batch`: repeated multipart field `files`; per-file results/errors.
- `GET /api/predictions?offset=0&limit=20&class_name=bike&search=truck`: paged history, optional category filter and filename/category/ID search.
- `GET /api/predictions/{id}`: stored prediction and all class probabilities.
- `GET /api/analytics/overview`: stored totals, category counts, average confidence, confidence buckets, and recent activity.
- `GET /api/analytics/trends?days=30`: daily counts derived from stored timestamps.

Accepted formats default to JPEG, PNG, WebP, and BMP. Invalid batch items are not stored. Oversized uploads and batches are rejected, and database write failures roll back.

## Testing

Run `.venv\\Scripts\\python.exe -m pytest backend/tests`. Integration tests use the real selected model, saved evaluation report, existing test manifest, and temporary SQLite storage.
