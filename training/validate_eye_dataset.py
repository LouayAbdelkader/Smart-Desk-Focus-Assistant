"""Read-only validation of the prepared eye dataset."""
import argparse
from collections import Counter
from pathlib import Path
from PIL import Image
from eye_data import CLASS_TO_IDX, EXTENSIONS

EXPECTED = {"train": {"Closed_Eyes": 1306, "Open_Eyes": 1175},
            "val": {"Closed_Eyes": 384, "Open_Eyes": 333},
            "test": {"Closed_Eyes": 310, "Open_Eyes": 492}}


def validate(root: Path):
    errors = []
    for split, classes in EXPECTED.items():
        for cls, expected in classes.items():
            folder = root / split / cls
            if not folder.is_dir():
                errors.append(f"Missing directory: {folder}"); continue
            files = sorted(p for p in folder.iterdir() if p.is_file())
            counts = Counter(p.suffix.lower() for p in files)
            if len(files) != expected: errors.append(f"{split}/{cls}: expected {expected}, found {len(files)}")
            dims, modes = Counter(), Counter()
            for path in files:
                if path.suffix.lower() not in EXTENSIONS:
                    errors.append(f"Unsupported image format: {path}"); continue
                try:
                    with Image.open(path) as im:
                        im.verify()
                    with Image.open(path) as im:
                        dims[im.size] += 1; modes[im.mode] += 1
                except Exception as exc:
                    errors.append(f"Unreadable image {path}: {exc}")
            print(f"{split}/{cls}: {len(files)} images; formats={dict(counts)}; dimensions={dict(dims)}; modes={dict(modes)}; label={CLASS_TO_IDX[cls]}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("datasets/eyes/processed"))
    args = parser.parse_args()
    problems = validate(args.data)
    for issue in problems: print(f"ERROR: {issue}")
    raise SystemExit(1 if problems else 0)
