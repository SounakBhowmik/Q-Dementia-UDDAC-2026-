import os
from collections import defaultdict
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


def extract_patient_id(filename):
    # Example: patient001_slice03.jpg → patient001
    return filename.split("_")[1]

class DementiaDataset(Dataset):
    def __init__(self, samples, transform=None):
        """
        samples: list of (img_path, label)
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        '''
        :param idx:
        :return: X, y <-- both are tensors
        '''
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("L") # for gray scale

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)
