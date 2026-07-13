# DACUD ADRD Hybrid QML Demo

Interactive research-demo app for MRI-based ADRD prediction with a dummy hybrid quantum-classical inference pipeline.

The current implementation exercises the full UI, API, model-selection, animation, and plotting flow with pre-trained hybrid quantum-classical checkpoints.

## Structure

- `frontend/` - Vite React dashboard
- `backend/` - FastAPI inference API
- `backend/app/model_registry.py` - model config validation, `get_model(...)`, checkpoint loading, preprocessing, single prediction, and batch comparison logic

## Backend Setup

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/api/health
```

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite, usually:

```text
http://127.0.0.1:5173
```

If the backend runs somewhere else, set:

```bash
VITE_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

## API Routes

### `POST /api/predict-single`

Multipart form fields:

- `image` - single MRI image file
- `number_of_qubits` - one of `8`, `10`, `12`, `16`
- `number_of_layers` - fixed at `2`
- `lambda_value` - `0.0` to `1.0` in steps of `0.1`

Response:

```json
{
  "classical_probability": 0.91,
  "quantum_probability": 0.87,
  "ensemble_probability": 0.91,
  "final_label": "Demented",
  "confidence_score": 0.82,
  "threshold": 0.5
}
```

### `POST /api/evaluate-qubits`

Multipart form fields:

- `demented_images` - one or more demented MRI images
- `non_demented_images` - one or more non-demented MRI images
- `number_of_layers` - fixed at `2`
- `lambda_value` - fixed at `0.2`
- `batch_size` - fixed at `16`

Response:

```json
{
  "lambda_value": 0.2,
  "number_of_layers": 2,
  "batch_size_used": 16,
  "results": [
    { "number_of_qubits": 8, "accuracy": 0.82, "precision": 0.8, "recall": 0.84, "f1_score": 0.82 },
    { "number_of_qubits": 10, "accuracy": 0.87, "precision": 0.86, "recall": 0.88, "f1_score": 0.87 }
  ]
}
```

## Model Loading

The intended integration point is `get_model(...)` in `backend/app/model_registry.py`.

The loader resolves checkpoints using:

```text
backend/app/Models/results_for_<n>Qubits/models_alpha/model_alpha_<alpha>_seed_<seed>.pt
```

`alpha` is the frontend `lambda_value`, formatted with two decimals. Seed `0` is tried first; if unavailable, the first matching seed is used.

The frontend should not need major changes if the response schema remains stable.

## Demo Notes

- Threshold rule: probability `>= 0.5` indicates demented.
- Ensemble probability is `max(classical_probability, quantum_probability)`.
- Single prediction supports `8`, `10`, `12`, and `16` qubits.
- Tab 2 fixes lambda at `0.2` and compares `8`, `10`, `12`, and `16` qubit models using accuracy, precision, recall, and F1 score.
- Backend preprocessing follows the validation helper path: grayscale, resize `64x64`, tensor conversion, normalize with mean `0.45` and std `0.5`.
- Demo Mode in Tab 1 creates a synthetic MRI-like image so the live flow can run without choosing a file.
- This application is a research demo only and is not for clinical use.
