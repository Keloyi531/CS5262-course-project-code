import os
from collections import defaultdict, Counter
from PIL import Image

ROOT = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset"

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")


def get_all_images_recursive(folder):
    """Return all image file paths under folder, recursively."""
    image_paths = []
    if not os.path.exists(folder):
        print(f"❌ Path does not exist: {folder}")
        return image_paths

    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(IMG_EXTENSIONS):
                image_paths.append(os.path.join(root, f))

    return sorted(image_paths)


def extract_serial_info(filename):
    """
    Try to extract numeric parts from filename for quick serial number inspection.
    Example: img_0012.png -> ['0012']
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    nums = []
    current = ""
    for ch in base:
        if ch.isdigit():
            current += ch
        else:
            if current:
                nums.append(current)
                current = ""
    if current:
        nums.append(current)
    return nums


def analyze_folder_recursive(folder_path):
    print(f"\n📂 Analyzing: {folder_path}")

    image_paths = get_all_images_recursive(folder_path)
    print(f"Total images (recursive): {len(image_paths)}")

    if len(image_paths) == 0:
        return image_paths, set()

    ext_count = defaultdict(int)
    resolutions = []
    unreadable = []
    rel_parent_counter = Counter()
    serial_samples = []

    for img_path in image_paths:
        ext = os.path.splitext(img_path)[1].lower()
        ext_count[ext] += 1

        rel_path = os.path.relpath(img_path, folder_path)
        parent_dir = os.path.dirname(rel_path)
        rel_parent_counter[parent_dir if parent_dir else "."] += 1

        if len(serial_samples) < 10:
            serial_samples.append((os.path.basename(img_path), extract_serial_info(img_path)))

        try:
            with Image.open(img_path) as img:
                resolutions.append(img.size)  # (width, height)
        except Exception:
            unreadable.append(img_path)

    print("Extensions:", dict(ext_count))

    print("\nSubfolder image counts:")
    for subfolder, count in sorted(rel_parent_counter.items()):
        print(f"  {subfolder}: {count}")

    if resolutions:
        unique_res = set(resolutions)
        print(f"\nUnique resolutions: {len(unique_res)}")
        print(f"Example resolutions: {list(unique_res)[:5]}")

        widths = [w for w, h in resolutions]
        heights = [h for w, h in resolutions]
        print(f"Width range:  {min(widths)} - {max(widths)}")
        print(f"Height range: {min(heights)} - {max(heights)}")

    print("\nSample filenames + extracted serial numbers:")
    for name, nums in serial_samples:
        print(f"  {name} -> {nums}")

    if unreadable:
        print(f"\n⚠️ Unreadable images: {len(unreadable)}")
        for p in unreadable[:5]:
            print("  ", p)

    return image_paths, set(image_paths)


def check_alignment(folder_a, folder_b, name_a="A", name_b="B"):
    print(f"\n🔍 Checking alignment between {name_a} and {name_b}")

    imgs_a, _ = analyze_folder_recursive(folder_a)
    imgs_b, _ = analyze_folder_recursive(folder_b)

    # match by basename without extension
    base_a = set(os.path.splitext(os.path.basename(f))[0] for f in imgs_a)
    base_b = set(os.path.splitext(os.path.basename(f))[0] for f in imgs_b)

    matched = base_a & base_b
    missing_in_b = base_a - base_b
    missing_in_a = base_b - base_a

    print(f"\nMatched pairs: {len(matched)}")
    print(f"Missing in {name_b}: {len(missing_in_b)}")
    print(f"Missing in {name_a}: {len(missing_in_a)}")

    if missing_in_b:
        print(f"Example missing in {name_b}: {list(sorted(missing_in_b))[:5]}")
    if missing_in_a:
        print(f"Example missing in {name_a}: {list(sorted(missing_in_a))[:5]}")


def analyze_dataset(root):
    print("\n================ DATASET OVERVIEW ================")

    for split in ["PSD_Train", "PSD_val", "PSD_Test"]:
        split_path = os.path.join(root, split)
        if not os.path.exists(split_path):
            print(f"⚠️ Split not found: {split_path}")
            continue

        print(f"\n========== {split} ==========")

        for sub in sorted(os.listdir(split_path)):
            sub_path = os.path.join(split_path, sub)
            if os.path.isdir(sub_path):
                analyze_folder_recursive(sub_path)


def main():
    print("ROOT path:", ROOT)
    print("Exists?", os.path.exists(ROOT))

    analyze_dataset(ROOT)

    # Example alignment check for training set
    check_alignment(
        os.path.join(ROOT, "PSD_Train", "PSD_Train_specular"),
        os.path.join(ROOT, "PSD_Train", "PSD_Train_diffuse"),
        "Specular",
        "Diffuse",
    )

    # Validation
    check_alignment(
        os.path.join(ROOT, "PSD_val", "PSD_val_specular"),
        os.path.join(ROOT, "PSD_val", "PSD_val_diffuse"),
        "Val Specular",
        "Val Diffuse",
    )

    # Test
    check_alignment(
        os.path.join(ROOT, "PSD_Test", "PSD_Test_specular"),
        os.path.join(ROOT, "PSD_Test", "PSD_Test_diffuse"),
        "Test Specular",
        "Test Diffuse",
    )

    print("\n✅ Done!")


if __name__ == "__main__":
    main()