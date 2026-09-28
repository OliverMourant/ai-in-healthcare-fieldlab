"""
Memory-efficient image dataset for the CNN pipeline.

The common way student teams blow up their RAM/VRAM is loading every image into
a numpy array up front (e.g. `np.array([load(p) for p in paths])`) before training
even starts. This loads one image at a time, on demand, per batch — the fix for
most "kernel died" / "CUDA out of memory" / "process killed" issues with image data.
"""
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class ClinicalImageDataset(Dataset):
    def __init__(self, metadata_csv, image_dir, id_col="id", label_col="label",
                 transform=None, image_size=224):
        self.df = pd.read_csv(metadata_csv)
        self.image_dir = Path(image_dir)
        self.id_col = id_col
        self.label_col = label_col
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_dir / f"{row[self.id_col]}.png"  # adjust extension/pattern as needed
        image = Image.open(img_path).convert("L")  # "L" = single-channel grayscale, common for CT/MRI
        image = image.resize((self.image_size, self.image_size))

        if self.transform:
            image = self.transform(image)
        else:
            import numpy as np
            image = torch.from_numpy(np.array(image, dtype="float32") / 255.0).unsqueeze(0)

        label = torch.tensor(row[self.label_col], dtype=torch.long)
        return image, label
