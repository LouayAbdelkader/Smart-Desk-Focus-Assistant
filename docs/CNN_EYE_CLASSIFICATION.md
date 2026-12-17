# Eye state CNN

This module classifies eye crops as `Closed_Eyes` (label 0) or `Open_Eyes` (label 1). It uses a custom PyTorch network initialized from scratch; there are no pretrained weights or transfer learning.

## Dataset and preprocessing

Only `datasets/eyes/processed/` is consumed. Its existing train, validation, and test splits are preserved. The raw images remain untouched. Current expected counts are train 1,306 closed / 1,175 open, validation 384 / 333, and test 310 / 492. The split is imbalanced; evaluation reports per-class scores. Source images are grayscale PNGs with varying dimensions. They are converted to RGB, resized to 64×64, converted to `[0,1]`, then normalized using mean and standard deviation `(0.5, 0.5, 0.5)`. Training augmentation applies horizontal mirroring and mild brightness variation only; validation/test are deterministic.

## Architecture

Four blocks each apply a 3×3 convolution, batch normalization, ReLU, and 2×2 max pooling, with channel widths 32, 64, 128, and 256. Adaptive average pooling reduces the feature map to 1×1. A 256→128 fully connected layer, ReLU and 0.5 dropout feed the two-logit output. Cross entropy consumes logits directly.

## Training and evaluation

AdamW starts at learning rate 0.001 and weight decay 0.0001. Training defaults to batch size 16, at most 50 epochs, seed 42, and early stopping after 8 unimproved validation-loss epochs. GPU is selected when available. A CUDA out-of-memory during the initial forward allocation probe reduces the batch size before optimizer updates begin. An OOM during an epoch is surfaced to the user; the script does not silently skip or partially retry that epoch. The test set is never loaded by training or used to select a checkpoint. The checkpoint is chosen by lowest validation loss and includes preprocessing metadata.

Validation reports folder counts, supported formats, dimensions, modes, and unreadable files; count or read errors return a non-zero status. `EyeDataset` also raises on corrupt images instead of silently dropping them.

## Outputs

Each training invocation creates a unique UTC run directory, for example `models/eyes/20261217T120000_123456Z/` and `results/eyes/20261217T120000_123456Z/`. Previous checkpoints are preserved and cannot be mistaken for the current run. A checkpoint is written to a temporary file beside its destination and atomically replaces the final checkpoint only after serialization succeeds. Checkpoints include weights, architecture, class mapping, preprocessing, optimizer, learning rate, weight decay, effective batch size, seed, epoch, best validation loss, and training settings. The model architecture itself is unchanged.

Every result directory has an atomic `run_status.json`. `in_progress` means training has started; `completed` is written only after history, plots, and best checkpoint have been saved; `interrupted` is recorded for Ctrl+C; `failed` includes the exception. If the process is forcibly terminated (for example, the terminal or machine closes), status can remain `in_progress`; treat it as incomplete. A best checkpoint from a prior completed validation epoch can remain in an interrupted or failed run directory, but is not a completed run. The evaluator's automatic selection considers only checkpoints whose status is `completed`; pass `--checkpoint` explicitly to evaluate a checkpoint from an interrupted run.

Training writes `training_history.csv`, `loss_curve.png`, and `accuracy_curve.png` under that run's results directory. Evaluation writes `classification_report.txt`, `confusion_matrix.txt`, `evaluation_metrics.json`, and `confusion_matrix.png` under `results/eyes/`. Metrics include accuracy and class-wise precision, recall, F1, and support. No checkpoint or results are included until the user runs the scripts.

## Manual PowerShell commands

From the repository root, after installing the appropriate PyTorch build for the machine:

```powershell
python training/validate_eye_dataset.py
python training/train_eye_cnn.py
python training/evaluate_eye_cnn.py
```

The training CLI also accepts `--epochs`, `--batch-size`, `--lr`, `--patience`, `--seed`, `--workers`, `--data`, `--output`, and `--results`. `--output` and `--results` are parent directories for unique run directories. Evaluation automatically chooses the latest completed checkpoint under `models/eyes`; use `--checkpoint <path>` to select another specific checkpoint. Evaluation accepts `--data`, `--checkpoint`, `--results`, and `--batch-size`.

## Inference

```python
from src.eye_classifier import EyeClassifier

classifier = EyeClassifier()  # loads models/eyes/20261217T175141_481441Z/best_eye_cnn.pth once
result = classifier.predict("path/to/eye.png")
print(result["class"], result["confidence"])
```

The same `predict` method also accepts a PIL image or an OpenCV BGR image crop. Its result contains `class`, the predicted-class `confidence`, and a `probabilities` mapping for both labels. Preprocessing matches training: RGB conversion, 64×64 bilinear resize, tensor conversion to `[0,1]`, and normalization using three-channel mean/std 0.5. The model is loaded once, moved to CUDA when available (CPU otherwise), put in evaluation mode, and called under inference mode. Missing checkpoints raise `FileNotFoundError`; unreadable paths and invalid crops raise `ValueError`.

## Application / webcam integration status

The supplied checkpoint is `models/eyes/20261217T175141_481441Z/best_eye_cnn.pth`. The existing `src/webcam.py`, `src/face_detector.py`, and `app.py` are placeholders, so this repository currently has no face/eye detection pipeline or established eye-region interface. `EyeClassifier.predict` is ready to classify a detected eye crop, including an OpenCV BGR crop, but does not detect faces or eyes and is not yet called by the application. Do not treat `python app.py` as a working webcam launch command until the project's detector and webcam loop are implemented and connected. Runtime performance and webcam behavior have not been validated.

Manual smoke check after the detector supplies a crop (run from the project root):

```powershell
python -c "from src.eye_classifier import EyeClassifier; c=EyeClassifier(); print(c.predict('path/to/eye.png'))"
```

Known limitation: the reported test metrics describe the offline dataset only. They do not guarantee webcam accuracy, latency, or behavior for eye crops from the future detector.

## Dependencies and reproducibility

Install a PyTorch/torchvision build compatible with the local CUDA driver (or CPU) before installing `requirements.txt`; the generic package entries do not select a CUDA wheel. Seeded Python, NumPy, and PyTorch RNGs plus deterministic cuDNN settings improve reproducibility, though hardware/kernel differences may still affect exact outcomes. Tests use synthetic inputs and do not require the full dataset or a GPU.
