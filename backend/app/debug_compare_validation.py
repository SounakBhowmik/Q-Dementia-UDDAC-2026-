from __future__ import annotations

import argparse
from pathlib import Path

from .model_registry import (
    FIXED_LAYERS,
    QUBIT_COMPARISON_LAMBDA,
    get_model,
    preprocess_mri_image,
    run_preprocessed_inference_with_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare backend preprocessing/inference with validation-style settings.")
    parser.add_argument("image", type=Path, help="Path to one MRI image to inspect.")
    parser.add_argument("--qubits", type=int, default=10)
    parser.add_argument("--lambda-value", type=float, default=QUBIT_COMPARISON_LAMBDA)
    parser.add_argument("--layers", type=int, default=FIXED_LAYERS)
    args = parser.parse_args()

    image_bytes = args.image.read_bytes()
    tensor = preprocess_mri_image(image_bytes)
    model = get_model(args.qubits, args.layers, args.lambda_value)
    prediction = run_preprocessed_inference_with_model(tensor, model, args.image.name)

    print("Validation-style backend transform:")
    print(f"  grayscale: yes")
    print(f"  resize: 64x64")
    print(f"  normalize: mean=0.45, std=0.5")
    print(f"  tensor shape: {tuple(tensor.shape)}")
    print(f"Model path: {model.model_path}")
    print(f"Prediction: {prediction}")


if __name__ == "__main__":
    main()
