from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .model_registry import (
    FIXED_LAYERS,
    QUBIT_COMPARISON_BATCH_SIZE,
    QUBIT_COMPARISON_LAMBDA,
    evaluate_batch,
    evaluate_qubit_comparison,
    get_model,
)


app = FastAPI(
    title="Hybrid Quantum-Classical ADRD Demo API",
    description="Inference API for MRI-based ADRD hybrid quantum-classical research demo workflows.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/predict-single")
async def predict_single(
    image: UploadFile = File(...),
    number_of_qubits: int = Form(...),
    number_of_layers: int = Form(FIXED_LAYERS),
    lambda_value: float = Form(...),
    seed: int = Form(0),
) -> dict:
    try:
        image_bytes = await image.read()
        if not image_bytes:
            raise ValueError("Uploaded image is empty")
        model = get_model(number_of_qubits, number_of_layers, lambda_value, seed)
        return await model.predict(image_bytes, image.filename or "uploaded-image")
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/evaluate-batch")
async def evaluate_batch_endpoint(
    demented_images: list[UploadFile] = File(...),
    non_demented_images: list[UploadFile] = File(...),
    number_of_qubits: int = Form(...),
    number_of_layers: int = Form(FIXED_LAYERS),
    seed: int = Form(0),
) -> dict:
    try:
        demented = [(await image.read(), image.filename or "demented") for image in demented_images]
        non_demented = [
            (await image.read(), image.filename or "non-demented") for image in non_demented_images
        ]
        results = await evaluate_batch(demented, non_demented, number_of_qubits, number_of_layers, seed)
        return {"results": results}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/evaluate-qubits")
async def evaluate_qubits_endpoint(
    demented_images: list[UploadFile] = File(...),
    non_demented_images: list[UploadFile] = File(...),
    lambda_value: float = Form(QUBIT_COMPARISON_LAMBDA),
    number_of_layers: int = Form(FIXED_LAYERS),
    batch_size: int = Form(QUBIT_COMPARISON_BATCH_SIZE),
    seed: int = Form(0),
) -> dict:
    try:
        demented = [(await image.read(), image.filename or "demented") for image in demented_images]
        non_demented = [
            (await image.read(), image.filename or "non-demented") for image in non_demented_images
        ]
        return await evaluate_qubit_comparison(
            demented,
            non_demented,
            number_of_layers=number_of_layers,
            lambda_value=lambda_value,
            seed=seed,
            batch_size=batch_size,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
