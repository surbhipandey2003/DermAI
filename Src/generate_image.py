import os
from PIL import Image
import torchvision.transforms as transforms
import random

# --- Configuration ---
INPUT_DIR = "dataset/val/normal"
OUTPUT_DIR = "dataset/val/normals"
TARGET_COUNT = 20

os.makedirs(OUTPUT_DIR, exist_ok=True)

augmenter = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=45),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1))
])

original_images = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

if not original_images:
    print("No images found in the input directory!")
    exit()

print(f"Found {len(original_images)} original images. Augmenting to {TARGET_COUNT}...")

current_count = 0

for img_name in original_images:
    img_path = os.path.join(INPUT_DIR, img_name)
    img = Image.open(img_path).convert("RGB")
    img.save(os.path.join(OUTPUT_DIR, f"orig_{img_name}"))
    current_count += 1

while current_count < TARGET_COUNT:
    base_img_name = random.choice(original_images)
    img_path = os.path.join(INPUT_DIR, base_img_name)
    img = Image.open(img_path).convert("RGB")
    
    aug_img = augmenter(img)
    
    new_filename = f"aug_{current_count}_{base_img_name}"
    aug_img.save(os.path.join(OUTPUT_DIR, new_filename))
    
    current_count += 1
    
    if current_count % 10 == 0:
        print(f"Generated {current_count} images...")

print("Augmentation complete!")