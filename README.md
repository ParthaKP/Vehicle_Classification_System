# Vehicle Classification System

A CNN-based vehicle image classifier for Bike, Car, Juggernaut, Minibus, Pickup, and Truck. The application uses the supplied dataset, genuinely trained Keras models, a FastAPI inference service, and SQLite prediction history.

## Requirements

- Windows PowerShell
- Python 3.10 (the Windows environment uses TensorFlow 2.10.1)
- Node.js 18+ and npm
- The supplied Tiny and Low Quality Vehicle Classification Dataset

## Python and dataset setup

Run these commands from the repository root:

    py -3.10 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    Copy-Item .env.example .env

Extract the supplied dataset beside the repository, or set `DATASET_ROOT` in `.env` to the extracted dataset path. The default is `..\Dataset (Vehicles)`. For example, to extract an archive stored in Downloads:

    Expand-Archive -LiteralPath "$HOME\Downloads\Dataset (Vehicles).zip" -DestinationPath (Join-Path (Get-Location).Path "..")

Inspect and prepare the data before training:

    python -m ml.preprocessing.prepare_dataset

This command produces inspection/cleaning reports and reproducible train, validation and test manifests. It preserves original images. Review `docs/dataset-preprocessing.md` and the generated reports if the extracted folder layout differs.

## Train and select models

Train both models using the existing manifests:

    python -m ml.training.train_custom_cnn
    python -m ml.training.train_mobilenet_v2
    python -m ml.evaluation.evaluate_models

The evaluation command writes the actual test comparison and selected-model configuration under `artifacts/`. The API and frontend require these generated artifacts. See [CNN and transfer-learning details](docs/model-evaluation-inference.md) and [custom CNN details](docs/custom-cnn-training.md).

## Start the backend

In a PowerShell window at the repository root:

    .\.venv\Scripts\Activate.ps1
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

The API uses `http://127.0.0.1:8000/api`; interactive OpenAPI docs are at `http://127.0.0.1:8000/docs`. The default SQLite file is `artifacts/predictions.sqlite3`. Use another PowerShell window for the frontend.

## Start the frontend

Install Node.js 18 or newer, then in a second PowerShell window:

    Set-Location .\frontend
    Copy-Item .env.example .env
    npm install
    npm run dev

Open the Vite URL shown in the terminal (normally `http://127.0.0.1:5173`). `VITE_API_BASE_URL` in `frontend/.env` points to the FastAPI `/api` base. The backend CORS setting defaults to the Vite development origin.

## Application use

- **Dashboard:** live prediction totals, category counts, most common category, average confidence, recent predictions, and daily trend.
- **Classify image:** drag/drop or browse, preview, run inference, review all probabilities and top three, and see processing time. Successful results are recorded in SQLite.
- **Batch classify:** submit multiple files and review each prediction or validation error.
- **Prediction history:** search filename/category/ID, filter by class, page through records, and open saved probability details.
- **Analytics:** database-derived category counts, confidence buckets, and daily trends.
- **Model performance:** saved test accuracy, macro precision/recall/F1, per-class metrics, confusion matrix, and custom CNN versus MobileNetV2 results.

All pages report loading/error/empty states. The dashboard header shows API/database/model readiness. Use the theme control to switch light and dark themes.

## API reference

See [backend API documentation](docs/backend-api.md) or open `/docs` while the backend is running.

- `GET /api/health`
- `GET /api/model/info`, `GET /api/model/metrics`
- `POST /api/predict`, `POST /api/predict/batch`
- `GET /api/predictions`, `GET /api/predictions/{id}`
- `GET /api/analytics/overview`, `GET /api/analytics/trends`

## Checks

    .\.venv\Scripts\python.exe -m pytest -q
    .\.venv\Scripts\python.exe -m pip check
    Set-Location .\frontend
    npm run build

## Known limitations

- This is image classification for a vehicle image; it does not locate multiple vehicles, detect objects, track traffic, or process a live camera stream.
- A confidence score is a model probability, not a guarantee that the prediction is correct or calibrated.
- Prediction history is stored in local SQLite by default; use a managed database and backups for multi-user production deployments.
- Evaluation uses the held-out test results for the requested final model comparison/selection, so those reported values are comparative and not an independent post-selection estimate.
- The frontend can only display history and trends returned by the configured backend. A fresh database correctly shows empty states until real predictions have been recorded.
