const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function parseResponse(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = payload.detail || "Request failed";
    throw new Error(Array.isArray(detail) ? detail.map((item) => item.msg).join(", ") : detail);
  }
  return payload;
}

export const api = {
  async predictSingle({ image, numberOfQubits, numberOfLayers, lambdaValue }) {
    const formData = new FormData();
    formData.append("image", image);
    formData.append("number_of_qubits", String(numberOfQubits));
    formData.append("number_of_layers", String(numberOfLayers));
    formData.append("lambda_value", String(lambdaValue));

    const response = await fetch(`${API_BASE_URL}/api/predict-single`, {
      method: "POST",
      body: formData,
    });
    return parseResponse(response);
  },

  async evaluateBatch({ dementedImages, nonDementedImages, numberOfQubits, numberOfLayers }) {
    const formData = new FormData();
    dementedImages.forEach((image) => formData.append("demented_images", image));
    nonDementedImages.forEach((image) => formData.append("non_demented_images", image));
    formData.append("number_of_qubits", String(numberOfQubits));
    formData.append("number_of_layers", String(numberOfLayers));

    const response = await fetch(`${API_BASE_URL}/api/evaluate-batch`, {
      method: "POST",
      body: formData,
    });
    return parseResponse(response);
  },

  async evaluateQubits({ dementedImages, nonDementedImages, lambdaValue, numberOfLayers, batchSize }) {
    const formData = new FormData();
    dementedImages.forEach((image) => formData.append("demented_images", image));
    nonDementedImages.forEach((image) => formData.append("non_demented_images", image));
    formData.append("lambda_value", String(lambdaValue));
    formData.append("number_of_layers", String(numberOfLayers));
    formData.append("batch_size", String(batchSize));

    const response = await fetch(`${API_BASE_URL}/api/evaluate-qubits`, {
      method: "POST",
      body: formData,
    });
    return parseResponse(response);
  },
};
