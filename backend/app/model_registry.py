from __future__ import annotations

import hashlib
import math
import os
import re
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable


ALLOWED_QUBITS = {8, 10, 12, 16}
QUBIT_COMPARISON_VALUES = [8, 10, 12, 16]
FIXED_LAYERS = 2
QUBIT_COMPARISON_LAMBDA = 0.2
QUBIT_COMPARISON_BATCH_SIZE = 16
THRESHOLD = 0.5
LAMBDA_VALUES = [round(i / 10, 1) for i in range(11)]
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "Models"
_MODEL_CACHE: dict[tuple[int, int, str, int], object] = {}
DEBUG_LOGGING = os.getenv("DACUD_DEBUG", "").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelConfig:
    number_of_qubits: int
    number_of_layers: int
    lambda_value: float
    seed: int = 0

    @property
    def alpha_str(self) -> str:
        return f"{self.lambda_value:.2f}"

    def validate(self) -> None:
        if self.number_of_qubits not in ALLOWED_QUBITS:
            raise ValueError("number_of_qubits must be one of 8, 10, 12, or 16")
        if self.number_of_layers != FIXED_LAYERS:
            raise ValueError("number_of_layers must be 2 for the current pretrained model family")
        if not 0 <= self.lambda_value <= 1:
            raise ValueError("lambda_value must be between 0 and 1")
        if abs(round(self.lambda_value * 10) - self.lambda_value * 10) > 1e-8:
            raise ValueError("lambda_value must use a step size of 0.1")


class RealHybridModel:
    def __init__(self, config: ModelConfig, model_path: Path, model, device):
        self.config = config
        self.model_path = model_path
        self.model = model
        self.device = device

    async def predict(self, image_bytes: bytes, filename: str = "") -> dict:
        return run_single_inference_with_model(image_bytes, self, filename)


class DummyHybridModel:
    """Explicit fallback for development only; real model loading is the default path."""

    def __init__(self, config: ModelConfig):
        self.config = config

    async def predict(self, image_bytes: bytes, filename: str = "") -> dict:
        base = _stable_unit_value(image_bytes, filename, self.config)
        classical_probability = _clamp(0.58 + 0.28 * math.sin(base * math.pi))
        quantum_probability = _clamp(0.55 + 0.24 * math.cos(base * math.pi))
        ensemble_probability = max(classical_probability, quantum_probability)
        return _format_prediction(
            classical_probability,
            quantum_probability,
            ensemble_probability,
            model_path="dummy-fallback",
        )


def get_model(
    number_of_qubits: int,
    number_of_layers: int,
    lambda_value: float,
    seed: int = 0,
    device=None,
    *,
    allow_dummy_fallback: bool = False,
):
    config = ModelConfig(number_of_qubits, number_of_layers, round(lambda_value, 1), seed)
    config.validate()

    try:
        return load_dual_head_model(
            config.number_of_qubits,
            config.number_of_layers,
            config.lambda_value,
            config.seed,
            device=device,
        )
    except Exception:
        if allow_dummy_fallback:
            return DummyHybridModel(config)
        raise


def preprocess_mri_image(file_bytes: bytes):
    try:
        torch = _require_torch()
        from PIL import Image

        image = Image.open(BytesIO(file_bytes)).convert("L")
        image = image.resize((64, 64))
        image_tensor = torch.as_tensor(list(image.getdata()), dtype=torch.float32)
        image_tensor = image_tensor.reshape(1, 1, 64, 64) / 255.0
        image_tensor = (image_tensor - 0.45) / 0.5
        return image_tensor
    except Exception as exc:
        raise ValueError(f"Image preprocessing failed: {exc}") from exc


def build_model_path(n_qubits: int, lambda_value: float, seed: int = 0) -> Path:
    alpha_str = f"{round(lambda_value, 1):.2f}"
    model_dir = MODELS_DIR / f"results_for_{n_qubits}Qubits" / "models_alpha"
    if not MODELS_DIR.exists():
        raise FileNotFoundError(f"Missing model root directory: {MODELS_DIR}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model directory: {model_dir}")

    exact_path = model_dir / f"model_alpha_{alpha_str}_seed_{seed}.pt"
    if exact_path.exists():
        return exact_path

    matches = sorted(
        model_dir.glob(f"model_alpha_{alpha_str}_seed_*.pt"),
        key=lambda path: _seed_sort_key(path.name),
    )
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"No model file found for {n_qubits} qubits and alpha/lambda {alpha_str} in {model_dir}"
    )


def load_dual_head_model(
    n_qubits: int,
    n_layers: int,
    lambda_value: float,
    seed: int = 0,
    device=None,
) -> RealHybridModel:
    config = ModelConfig(n_qubits, n_layers, round(lambda_value, 1), seed)
    config.validate()
    model_path = build_model_path(config.number_of_qubits, config.lambda_value, config.seed)
    actual_seed = _seed_sort_key(model_path.name)
    torch = _require_torch()
    resolved_device = _resolve_device(torch, device)
    cache_key = (
        config.number_of_qubits,
        config.number_of_layers,
        config.alpha_str,
        actual_seed,
        str(resolved_device),
    )
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model = _load_checkpoint_into_model(torch, model_path, config, resolved_device)
    model.to(resolved_device)
    model.eval()

    wrapped = RealHybridModel(config, model_path, model, resolved_device)
    _MODEL_CACHE[cache_key] = wrapped
    _debug_log(
        "[model-loader]",
        f"qubits={config.number_of_qubits}",
        f"layers={config.number_of_layers}",
        f"lambda={config.lambda_value:.1f}",
        f"alpha={config.alpha_str}",
        f"seed={actual_seed}",
        f"path={model_path}",
        f"device={resolved_device}",
    )
    return wrapped


def run_single_inference(
    image_bytes: bytes,
    n_qubits: int,
    n_layers: int,
    lambda_value: float,
    seed: int = 0,
) -> dict:
    model = get_model(n_qubits, n_layers, lambda_value, seed)
    return run_single_inference_with_model(image_bytes, model)


def run_single_inference_with_model(image_bytes: bytes, wrapped_model: RealHybridModel, filename: str = "") -> dict:
    try:
        image_tensor = preprocess_mri_image(image_bytes).to(wrapped_model.device)
        return run_preprocessed_inference_with_model(image_tensor, wrapped_model, filename)
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Inference failed: {exc}") from exc


def run_preprocessed_inference_with_model(image_tensor, wrapped_model: RealHybridModel, filename: str = "") -> dict:
    try:
        torch = _require_torch()
        image_tensor = image_tensor.to(wrapped_model.device)
        _debug_log(
            "[inference]",
            f"file={filename or 'uploaded-image'}",
            f"tensor_shape={tuple(image_tensor.shape)}",
            f"model={wrapped_model.model_path}",
        )
        with torch.no_grad():
            output = wrapped_model.model(image_tensor)
        classical_probability, quantum_probability = _extract_probabilities(torch, output)
        ensemble_probability = max(classical_probability, quantum_probability)
        return _format_prediction(
            classical_probability,
            quantum_probability,
            ensemble_probability,
            model_path=str(wrapped_model.model_path),
        )
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Inference failed: {exc}") from exc


async def evaluate_batch(
    demented_images: Iterable[tuple[bytes, str]],
    non_demented_images: Iterable[tuple[bytes, str]],
    number_of_qubits: int,
    number_of_layers: int,
    seed: int = 0,
) -> list[dict]:
    demented = list(demented_images)
    non_demented = list(non_demented_images)
    if not demented or not non_demented:
        raise ValueError("Upload at least one demented and one non-demented image")

    demented_tensors = [(preprocess_mri_image(image_bytes), filename) for image_bytes, filename in demented]
    non_demented_tensors = [
        (preprocess_mri_image(image_bytes), filename) for image_bytes, filename in non_demented
    ]

    results: list[dict] = []
    for lambda_value in LAMBDA_VALUES:
        model = get_model(number_of_qubits, number_of_layers, lambda_value, seed)
        y_true: list[int] = []
        y_pred: list[int] = []

        for image_tensor, filename in demented_tensors:
            prediction = run_preprocessed_inference_with_model(image_tensor, model, filename)
            y_true.append(1)
            y_pred.append(1 if prediction["ensemble_probability"] >= THRESHOLD else 0)

        for image_tensor, filename in non_demented_tensors:
            prediction = run_preprocessed_inference_with_model(image_tensor, model, filename)
            y_true.append(0)
            y_pred.append(1 if prediction["ensemble_probability"] >= THRESHOLD else 0)

        accuracy = sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true)
        true_positives = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        predicted_positives = sum(y_pred)
        precision = true_positives / predicted_positives if predicted_positives else 0.0

        results.append(
            {
                "lambda": lambda_value,
                "accuracy": round(accuracy, 3),
                "precision": round(precision, 3),
            }
        )

    return results


async def evaluate_qubit_comparison(
    demented_images: Iterable[tuple[bytes, str]],
    non_demented_images: Iterable[tuple[bytes, str]],
    number_of_layers: int = FIXED_LAYERS,
    lambda_value: float = QUBIT_COMPARISON_LAMBDA,
    seed: int = 0,
    batch_size: int = QUBIT_COMPARISON_BATCH_SIZE,
) -> dict:
    config = ModelConfig(QUBIT_COMPARISON_VALUES[0], number_of_layers, round(lambda_value, 1), seed)
    config.validate()
    if round(lambda_value, 1) != QUBIT_COMPARISON_LAMBDA:
        raise ValueError("Qubit comparison requires lambda_value = 0.2")
    if batch_size != QUBIT_COMPARISON_BATCH_SIZE:
        raise ValueError("Qubit comparison requires batch_size = 16")

    selected_demented, selected_non_demented = _select_balanced_batch(
        list(demented_images),
        list(non_demented_images),
        batch_size,
    )
    if not selected_demented or not selected_non_demented:
        raise ValueError("Upload at least one demented and one non-demented image")

    samples = [(image_bytes, filename, 1) for image_bytes, filename in selected_demented] + [
        (image_bytes, filename, 0) for image_bytes, filename in selected_non_demented
    ]
    tensors = [preprocess_mri_image(image_bytes) for image_bytes, _, _ in samples]
    labels = [label for _, _, label in samples]
    filenames = [filename for _, filename, _ in samples]

    results = []
    for n_qubits in QUBIT_COMPARISON_VALUES:
        model = get_model(n_qubits, number_of_layers, lambda_value, seed)
        predictions = _predict_labels_for_tensors(tensors, filenames, model, batch_size)
        metrics = _compute_binary_metrics(labels, predictions)
        results.append({"number_of_qubits": n_qubits, **metrics})

    return {
        "lambda_value": QUBIT_COMPARISON_LAMBDA,
        "number_of_layers": FIXED_LAYERS,
        "batch_size_used": len(samples),
        "results": results,
    }


def label_for_probability(probability: float) -> str:
    return "Demented" if probability >= THRESHOLD else "Non-demented"


def _load_checkpoint_into_model(torch, model_path: Path, config: ModelConfig, device):
    dual_head_module = _import_dual_head_module()
    model_cls = dual_head_module.DualHeadModel
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint

    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint format in {model_path}: {type(checkpoint).__name__}")

    model = _instantiate_dual_head_model(model_cls, config)
    state_dict = _extract_state_dict(torch, checkpoint)
    state_dict = _normalize_state_dict_keys(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        _debug_log(f"[model-loader] unexpected checkpoint keys for {model_path.name}: {unexpected[:8]}")
    required_missing = [key for key in missing if not key.startswith("quantum_head") or config.lambda_value < 1.0]
    if required_missing:
        raise RuntimeError(f"Checkpoint is missing required model keys: {required_missing[:8]}")
    return model


def _instantiate_dual_head_model(model_cls, config: ModelConfig):
    attempts = [
        {"n_qubits": config.number_of_qubits, "n_layers": config.number_of_layers},
        {"number_of_qubits": config.number_of_qubits, "number_of_layers": config.number_of_layers},
        {"feature_dim": 64},
        {},
    ]
    errors: list[str] = []
    for kwargs in attempts:
        try:
            return model_cls(**kwargs)
        except TypeError as exc:
            errors.append(str(exc))
    raise RuntimeError(f"Could not instantiate DualHeadModel. Tried common constructor signatures: {errors}")


def _extract_state_dict(torch, checkpoint: dict):
    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    if checkpoint and all(hasattr(value, "shape") for value in checkpoint.values()):
        return checkpoint
    raise RuntimeError(f"Unsupported checkpoint dictionary keys: {list(checkpoint.keys())[:20]}")


def _normalize_state_dict_keys(state_dict: dict) -> dict:
    normalized = {}
    for key, value in state_dict.items():
        clean_key = key
        for prefix in ("module.", "model."):
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix) :]
        normalized[clean_key] = value
    return normalized


def _extract_probabilities(torch, output) -> tuple[float, float]:
    if isinstance(output, (tuple, list)) and len(output) >= 2:
        classical_output, quantum_output = output[0], output[1]
    elif isinstance(output, dict):
        classical_output = _first_existing_output(output, ("classical", "classical_logits", "logits_c"))
        quantum_output = _first_existing_output(output, ("quantum", "quantum_logits", "logits_q"))
        if classical_output is None or quantum_output is None:
            raise RuntimeError(f"Could not find classical/quantum outputs in model output keys: {list(output.keys())}")
    else:
        raise RuntimeError(f"Unsupported model output type: {type(output).__name__}")

    _debug_log(
        "[inference]",
        f"raw_output_type={type(output).__name__}",
        f"classical_shape={getattr(classical_output, 'shape', None)}",
        f"quantum_shape={getattr(quantum_output, 'shape', None)}",
    )
    classical_probability = torch.sigmoid(classical_output.reshape(-1)[0]).item()
    quantum_probability = torch.sigmoid(quantum_output.reshape(-1)[0]).item()
    return float(classical_probability), float(quantum_probability)


def _extract_probability_vectors(torch, output) -> tuple[list[float], list[float]]:
    if isinstance(output, (tuple, list)) and len(output) >= 2:
        classical_output, quantum_output = output[0], output[1]
    elif isinstance(output, dict):
        classical_output = _first_existing_output(output, ("classical", "classical_logits", "logits_c"))
        quantum_output = _first_existing_output(output, ("quantum", "quantum_logits", "logits_q"))
        if classical_output is None or quantum_output is None:
            raise RuntimeError(f"Could not find classical/quantum outputs in model output keys: {list(output.keys())}")
    else:
        raise RuntimeError(f"Unsupported model output type: {type(output).__name__}")

    return (
        torch.sigmoid(classical_output.reshape(-1)).detach().cpu().tolist(),
        torch.sigmoid(quantum_output.reshape(-1)).detach().cpu().tolist(),
    )


def _first_existing_output(output: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in output:
            return output[key]
    return None


def _predict_labels_for_tensors(tensors, filenames: list[str], wrapped_model: RealHybridModel, batch_size: int) -> list[int]:
    torch = _require_torch()
    predictions: list[int] = []
    _debug_log(
        "[batch-inference]",
        f"model={wrapped_model.model_path}",
        f"eval={not wrapped_model.model.training}",
        f"samples={len(tensors)}",
    )
    with torch.no_grad():
        for start in range(0, len(tensors), batch_size):
            batch_tensors = tensors[start : start + batch_size]
            batch = torch.cat(batch_tensors, dim=0).to(wrapped_model.device)
            _debug_log("[batch-inference]", f"batch_shape={tuple(batch.shape)}")
            output = wrapped_model.model(batch)
            classical_probs, quantum_probs = _extract_probability_vectors(torch, output)
            for classical_probability, quantum_probability in zip(classical_probs, quantum_probs):
                ensemble_probability = max(float(classical_probability), float(quantum_probability))
                predictions.append(1 if ensemble_probability >= THRESHOLD else 0)
    return predictions


def _select_balanced_batch(
    demented_images: list[tuple[bytes, str]],
    non_demented_images: list[tuple[bytes, str]],
    batch_size: int,
) -> tuple[list[tuple[bytes, str]], list[tuple[bytes, str]]]:
    if not demented_images or not non_demented_images:
        return [], []
    total_available = len(demented_images) + len(non_demented_images)
    if total_available <= batch_size:
        return demented_images, non_demented_images

    half = batch_size // 2
    demented_count = min(len(demented_images), half)
    non_demented_count = min(len(non_demented_images), half)
    remaining = batch_size - demented_count - non_demented_count
    if remaining and len(demented_images) > demented_count:
        add = min(remaining, len(demented_images) - demented_count)
        demented_count += add
        remaining -= add
    if remaining and len(non_demented_images) > non_demented_count:
        non_demented_count += min(remaining, len(non_demented_images) - non_demented_count)
    return demented_images[:demented_count], non_demented_images[:non_demented_count]


def _compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    total = len(y_true)
    true_positives = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    true_negatives = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    false_positives = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    false_negatives = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    accuracy = (true_positives + true_negatives) / total if total else 0.0
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1_score": round(f1_score, 3),
    }


def _format_prediction(
    classical_probability: float,
    quantum_probability: float,
    ensemble_probability: float,
    *,
    model_path: str | None = None,
) -> dict:
    response = {
        "classical_probability": round(float(classical_probability), 3),
        "quantum_probability": round(float(quantum_probability), 3),
        "ensemble_probability": round(float(ensemble_probability), 3),
        "final_label": label_for_probability(float(ensemble_probability)),
        "confidence_score": round(abs(float(ensemble_probability) - THRESHOLD) * 2, 3),
        "threshold": THRESHOLD,
    }
    if model_path is not None:
        response["model_path"] = model_path
    return response


def _import_dual_head_module():
    try:
        if str(APP_DIR) not in sys.path:
            sys.path.insert(0, str(APP_DIR))
        from . import DualHead as dual_head_module

        sys.modules.setdefault("DualHead", dual_head_module)
        return dual_head_module
    except ImportError as exc:
        raise RuntimeError(
            "Could not import DualHeadModel. Install torch and pennylane, and ensure backend/app/DualHead.py is present."
        ) from exc


def _require_torch():
    try:
        import torch

        if not hasattr(torch, "load"):
            raise ImportError("imported torch module is incomplete")
        return torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for real model inference. Install backend dependencies first.") from exc


def _resolve_device(torch, device):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_sort_key(filename: str) -> int:
    match = re.search(r"_seed_(\d+)\.pt$", filename)
    return int(match.group(1)) if match else 10**9


def _stable_unit_value(image_bytes: bytes, filename: str, config: ModelConfig) -> float:
    digest = hashlib.sha256()
    digest.update(image_bytes[:4096])
    digest.update(filename.encode("utf-8", errors="ignore"))
    digest.update(f"{config.number_of_qubits}-{config.number_of_layers}-{config.lambda_value}".encode())
    value = int.from_bytes(digest.digest()[:8], "big")
    return value / (2**64 - 1)


def _clamp(value: float, lower: float = 0.03, upper: float = 0.97) -> float:
    return max(lower, min(upper, value))


def _debug_log(*parts) -> None:
    if DEBUG_LOGGING:
        print(*parts)
