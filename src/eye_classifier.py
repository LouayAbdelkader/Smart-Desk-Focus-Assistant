"""Reusable inference for the trained custom CNN; accepts image paths or crops."""
from pathlib import Path
import sys
from typing import Union
import torch
from PIL import Image, UnidentifiedImageError
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.eye_classification.custom_cnn import CustomEyeCNN
from training.eye_data import preprocess_image

CHECKPOINT_PATH = Path("models/eyes/20261217T175141_481441Z/best_eye_cnn.pth")
CLASS_TO_IDX = {"Closed_Eyes": 0, "Open_Eyes": 1}
IDX_TO_CLASS = {value: key for key, value in CLASS_TO_IDX.items()}


class EyeClassifier:
    """Load once and reuse: result keys are ``class`` and ``confidence``."""
    def __init__(self, checkpoint=CHECKPOINT_PATH, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Eye CNN checkpoint not found: {path}. Check the trained checkpoint path or pass checkpoint=...")
        try:
            self.checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        except Exception as exc:
            raise RuntimeError(f"Could not load eye CNN checkpoint {path}: {exc}") from exc
        mapping = self.checkpoint.get("class_to_idx", CLASS_TO_IDX)
        if mapping != CLASS_TO_IDX:
            raise ValueError(f"Checkpoint class mapping must be {CLASS_TO_IDX}; found {mapping}")
        self.model = CustomEyeCNN().to(self.device)
        try:
            self.model.load_state_dict(self.checkpoint["model_state_dict"])
        except (KeyError, RuntimeError) as exc:
            raise ValueError(f"Checkpoint weights are incompatible with CustomEyeCNN: {exc}") from exc
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Union[str, Path, Image.Image, object]):
        """Predict an eye image path, PIL image, or OpenCV BGR NumPy crop.

        OpenCV arrays are interpreted as BGR. No face/eye detection is performed.
        """
        if isinstance(image, (str, Path)):
            path = Path(image)
            try:
                with Image.open(path) as im: image = im.convert("RGB")
            except (FileNotFoundError, PermissionError, UnidentifiedImageError, OSError) as exc:
                raise ValueError(f"Cannot read eye image {path}: {exc}") from exc
        elif not isinstance(image, Image.Image):
            try:
                import numpy as np
                array = np.asarray(image)
                if array.ndim != 3 or array.shape[2] not in (3, 4):
                    raise ValueError(f"Expected HxWx3/4 OpenCV crop; got shape {array.shape}")
                array = array[:, :, :3][:, :, ::-1].copy()  # OpenCV BGR -> RGB
                image = Image.fromarray(array, mode="RGB")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid eye image/crop: {exc}") from exc
        else:
            image = image.convert("RGB")
        x = preprocess_image(image, self.checkpoint.get("image_size",64), self.checkpoint.get("mean",[.5]*3), self.checkpoint.get("std",[.5]*3)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        index = int(probs.argmax().item())
        return {"class": IDX_TO_CLASS[index], "confidence": float(probs[index].item()),
                "probabilities": {name: float(probs[label].item()) for name, label in CLASS_TO_IDX.items()}}
