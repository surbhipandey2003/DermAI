import pandas as pd
import os
import shutil


metadata_path = r"C:\Users\rupal\Dermaweb\Backend\Data\HAM10000_metadata.csv"
image_folder = r"C:\Users\rupal\Dermaweb\Backend\Data\HAM10000_images"
output_folder = r"C:\Users\rupal\Dermaweb\Backend\Data\HAM10000"


df = pd.read_csv(metadata_path)

classes = sorted(df['dx'].unique())
print("Classes found:", classes)

os.makedirs(output_folder, exist_ok=True)

for c in classes:
    class_path = os.path.join(output_folder, c)
    os.makedirs(class_path, exist_ok=True)

missing = 0

for _, row in df.iterrows():
    image_id = row['image_id']
    label = row['dx']
    filename = image_id + ".jpg"

    src = os.path.join(image_folder, filename)

    if os.path.exists(src):
        dest = os.path.join(output_folder, label, filename)
        shutil.copy(src, dest)
    else:
        missing += 1

print("Dataset organized successfully!")
print("Missing images:", missing)