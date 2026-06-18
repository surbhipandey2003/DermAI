import os
import random
import shutil

SOURCE_DIR = "data/HAM10000"
OUTPUT_DIR = "dataset"
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 123

random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
print("Classes:", classes)

for cls in classes:
    all_files = [f for f in os.listdir(os.path.join(SOURCE_DIR, cls)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(all_files)

    n = len(all_files)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    train_files = all_files[:n_train]
    val_files = all_files[n_train:n_train + n_val]
    test_files = all_files[n_train + n_val:]

    for f in train_files:
        src = os.path.join(SOURCE_DIR, cls, f)
        dst_dir = os.path.join(OUTPUT_DIR, "train", cls)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(src, os.path.join(dst_dir, f))

    for f in val_files:
        src = os.path.join(SOURCE_DIR, cls, f)
        dst_dir = os.path.join(OUTPUT_DIR, "val", cls)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(src, os.path.join(dst_dir, f))

    for f in test_files:
        src = os.path.join(SOURCE_DIR, cls, f)
        dst_dir = os.path.join(OUTPUT_DIR, "test", cls)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(src, os.path.join(dst_dir, f))

    print(f"Class {cls}: total={n}, train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")

print("Dataset split complete.")