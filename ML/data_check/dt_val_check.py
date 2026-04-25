from pathlib import Path

# =========================
# Set your validation paths
# =========================
diffuse_dir = Path(r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_diffuse")
specular_dir = Path(r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_specular")


def get_files_by_ext(folder: Path, ext: str):
    """
    Return a sorted list of exact filenames with the given extension
    (non-recursive; use rglob if you want recursive).
    """
    return sorted([p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ext.lower()])


def report_folder(folder: Path, folder_name: str):
    print("=" * 80)
    print(f"Inspecting folder: {folder_name}")
    print(f"Path: {folder}")

    if not folder.exists():
        print("ERROR: Folder does not exist.")
        return [], []

    png_files = get_files_by_ext(folder, ".png")
    jpg_files = get_files_by_ext(folder, ".jpg")

    print("\n--- PNG files ---")
    print(f"Total .png images: {len(png_files)}")
    # for f in png_files:
    #     print(f)

    print("\n--- JPG files ---")
    print(f"Total .jpg images: {len(jpg_files)}")
    # for f in jpg_files:
    #     print(f)

    return png_files, jpg_files


def compare_lists(list_a, list_b, name_a, name_b, ext_label):
    set_a = set(list_a)
    set_b = set(list_b)

    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    matched = sorted(set_a & set_b)

    print("\n" + "=" * 80)
    print(f"Matching check for {ext_label}")
    print(f"{name_a}: {len(set_a)} files")
    print(f"{name_b}: {len(set_b)} files")
    print(f"Matched filenames: {len(matched)}")

    print(f"\nFiles only in {name_a}: {len(only_a)}")
    for f in only_a:
        print(f)

    print(f"\nFiles only in {name_b}: {len(only_b)}")
    for f in only_b:
        print(f)

    return matched, only_a, only_b


# =========================
# Run inspection
# =========================
diffuse_png, diffuse_jpg = report_folder(diffuse_dir, "PSD_val_diffuse")
specular_png, specular_jpg = report_folder(specular_dir, "PSD_val_specular")

# =========================
# Compare PNG matches
# =========================
compare_lists(
    diffuse_png,
    specular_png,
    "PSD_val_diffuse (.png)",
    "PSD_val_specular (.png)",
    ".png"
)

# =========================
# Compare JPG matches
# =========================
compare_lists(
    diffuse_jpg,
    specular_jpg,
    "PSD_val_diffuse (.jpg)",
    "PSD_val_specular (.jpg)",
    ".jpg"
)