import os
from collections import Counter

# ====== Set your dataset root here ======
dataset_root = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset"

# Folders to check
target_folders = [
    "PSD_Dataset",   # whole dataset root
    "PSD_Train",
    "PSD_val",
    "PSD_Test",      # if your folder is really named PDS_Test, change this line
]

# Image extensions to count
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def count_images_recursive(folder_path):
    total = 0
    ext_counter = Counter()

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_exts:
                total += 1
                ext_counter[ext] += 1

    return total, ext_counter

print("=" * 70)
print("IMAGE COUNT SUMMARY")
print("=" * 70)

for folder_name in target_folders:
    if folder_name == "PSD_Dataset":
        folder_path = dataset_root
    else:
        folder_path = os.path.join(dataset_root, folder_name)

    if not os.path.exists(folder_path):
        print(f"\n[WARNING] Folder not found: {folder_path}")
        continue

    total, ext_counter = count_images_recursive(folder_path)

    print(f"\nFolder: {folder_name}")
    print(f"Path:   {folder_path}")
    print(f"Total images: {total}")

    if ext_counter:
        print("Breakdown by extension:")
        for ext, count in sorted(ext_counter.items()):
            print(f"  {ext}: {count}")
    else:
        print("No image files found.")