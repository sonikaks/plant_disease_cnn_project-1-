"""Split class-folder image dataset into train/validation/test folders."""
from pathlib import Path
import random
import shutil

SOURCE = Path("data/raw/PlantVillage")
DEST = Path("data/split")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {SOURCE}. Put class folders inside it."
        )
    random.seed(SEED)
    classes = [p for p in SOURCE.iterdir() if p.is_dir()]
    if not classes:
        raise ValueError(f"No class folders found in {SOURCE}")

    if DEST.exists():
        shutil.rmtree(DEST)
    for class_dir in sorted(classes):
        images = [p for p in class_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS]
        random.shuffle(images)
        n = len(images)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        split_items = {
            "train": images[:n_train],
            "val": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:],
        }
        for split, paths in split_items.items():
            target = DEST / split / class_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for image_path in paths:
                shutil.copy2(image_path, target / image_path.name)
        print(f"{class_dir.name}: {len(images)} images")

    print(f"\nDataset split complete: {DEST}")
    print("Train 70% | Validation 15% | Test 15%")

if __name__ == "__main__":
    main()
