"""Shared image loading, preprocessing, augmentation, and dataset checks."""
from pathlib import Path
import random
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset

CLASS_TO_IDX = {"Closed_Eyes": 0, "Open_Eyes": 1}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def preprocess_image(image: Image.Image, size: int = 64, mean=(0.5,)*3, std=(0.5,)*3):
    image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = tensor.reshape(size, size, 3).permute(2, 0, 1).float().div_(255)
    return (tensor - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)


class EyeDataset(Dataset):
    def __init__(self, root, split, image_size=64, mean=(0.5,)*3, std=(0.5,)*3, augment=False):
        self.root, self.split, self.image_size = Path(root), split, image_size
        self.mean, self.std, self.augment = tuple(mean), tuple(std), augment
        self.samples = []
        for name, label in CLASS_TO_IDX.items():
            folder = self.root / split / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Required class directory missing: {folder}")
            self.samples.extend((p, label) for p in sorted(folder.iterdir())
                                if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not self.samples:
            raise ValueError(f"No supported images found for split {split!r} under {self.root}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as im:
            image = im.convert("RGB")
        if self.augment:
            if random.random() < 0.5: image = ImageOps.mirror(image)
            if random.random() < 0.25: image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        return preprocess_image(image, self.image_size, self.mean, self.std), label
