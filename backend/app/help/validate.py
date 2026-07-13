# this file will be used to validate individual models on the val set of data.

from data.split import build_patient_index, patient_wise_split
from data.loaders import create_dataloaders
from Utils_train import *
import os

def validate(model, alpha):
    patient_dict = build_patient_index("Dataset")
    train_samples, val_samples = patient_wise_split(
        patient_dict,
        seed=158  # We fix the train test val split at the beginning of the experiemnt and never change it
    )

    _, val_loader = create_dataloaders(
        train_samples,
        val_samples
    )
    val_metrics = validate_one_epoch_with_metrics(model, val_loader, alpha)
    return val_metrics

def main():
    # load the model
    alpha= 0.2
    model_path = "alpha_results/model_alpha_0.20.pt"  # Update this path
    model = DualHeadModel().to(device)
    initialize_heads(model)
    model.load_state_dict(torch.load(model_path,  map_location=torch.device('cpu')))
    val_mat = validate(model, alpha)
    print(val_mat)

if __name__ == "__main__":
    main()