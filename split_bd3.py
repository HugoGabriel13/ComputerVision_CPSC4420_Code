import random
import shutil
from pathlib import Path

random.seed(42)

# Source folder that currently contains:
# train/
#   other_environment/
#       Bathroom/
#       Bedroom/
#       Dinning/
#       Kitchen/
#       Livingroom/
#   Walls_surface/
#       algae/
#       crack/
#       no_defect/
#       peeling/
#       spalling/
#       stain/
SOURCE_DIR = Path("/Users/macbook/Desktop/CPSC_4420/BD3_original/train")

# Final YOLO-ready dataset
OUTPUT_DIR = Path("/Users/macbook/Desktop/CPSC_4420/BD3_selection_dataset")

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Create output split folders
for split in ["train", "val", "test"]:
    (OUTPUT_DIR / split).mkdir(parents=True, exist_ok=True)

# Dictionary to collect all images by final class
class_to_images = {
    "other_environment": [],
    "algae": [],
    "crack": [],
    "no_defect": [],
    "peeling": [],
    "spalling": [],
    "stain": [],
}

# 1) Collect "other_environment" images from all room folders
other_env_dir = SOURCE_DIR / "other_environment"
if other_env_dir.exists():
    for room_dir in other_env_dir.iterdir():
        if not room_dir.is_dir():
            continue
        room_images = [p for p in room_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        class_to_images["other_environment"].extend(room_images)

# 2) Collect wall surface defect images
walls_dir = SOURCE_DIR / "Walls_surface"
if walls_dir.exists():
    for defect_dir in walls_dir.iterdir():
        if not defect_dir.is_dir():
            continue
        class_name = defect_dir.name.replace(" ", "")
        if class_name not in class_to_images:
            print(f"Warning: skipping unexpected class '{class_name}'")
            continue
        defect_images = [p for p in defect_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        class_to_images[class_name].extend(defect_images)

# 3) Split each final class separately
for class_name, images in class_to_images.items():
    random.shuffle(images)

    n = len(images)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_files = images[:n_train]
    val_files = images[n_train:n_train + n_val]
    test_files = images[n_train + n_val:]

    split_map = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }

    for split_name, split_files in split_map.items():
        split_class_dir = OUTPUT_DIR / split_name / class_name
        split_class_dir.mkdir(parents=True, exist_ok=True)

        for img_path in split_files:
            dest_path = split_class_dir / img_path.name

            # avoid overwrite if same filename appears in different folders
            counter = 1
            while dest_path.exists():
                dest_path = split_class_dir / f"{img_path.stem}_{counter}{img_path.suffix}"
                counter += 1

            shutil.copy2(img_path, dest_path)

    print(f"{class_name}: total={n}, train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")

print("Done. New YOLO-ready dataset created.")