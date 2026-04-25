import os
import glob
import random
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib


# =========================
# User settings
# =========================
train_diffuse_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_diffuse"
train_specular_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_specular"

val_diffuse_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_diffuse"
val_specular_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_specular"

test_diffuse_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_diffuse"
test_specular_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_specular"

output_dir = r"C:\CondaCode\specular_highlight\output\ML\rdm_frst_rgrs_resplit"
os.makedirs(output_dir, exist_ok=True)

image_exts = ["*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG"]

# how many pixels to sample per training image pair
pixels_per_image = 10000

# total cap for training samples to avoid huge memory use
max_total_samples = 1805000

# model parameters
n_estimators = 100
max_depth = 20
random_state = 42
n_jobs = -1


# =========================
# Helper functions
# =========================
def list_images(folder):
    files = []
    for ext in image_exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def get_basename_no_ext(path):
    return os.path.splitext(os.path.basename(path))[0]


def build_pair_list(diffuse_dir, specular_dir):
    """
    Pair images by sorted order only.
    Assumes the files in diffuse_dir and specular_dir are already aligned.
    """
    diffuse_files = list_images(diffuse_dir)
    specular_files = list_images(specular_dir)

    diffuse_files.sort()
    specular_files.sort()

    assert len(diffuse_files) == len(specular_files), (
        f"Mismatch in number of diffuse and specular images!\n"
        f"Diffuse: {len(diffuse_files)}\n"
        f"Specular: {len(specular_files)}"
    )

    pairs = list(zip(diffuse_files, specular_files))
    print(f"Paired by order from:\n  {diffuse_dir}\n  {specular_dir}\n  -> {len(pairs)} pairs")
    return pairs


def load_rgb_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float32) / 255.0


def sample_pixels_from_pair(diffuse_path, specular_path, n_samples=5000):
    """
    Input  = specular image
    Target = diffuse image
    Features = [R, G, B, y/H, x/W]
    """
    y_img = load_rgb_image(diffuse_path)   # target
    x_img = load_rgb_image(specular_path)  # input

    if x_img.shape != y_img.shape:
        raise ValueError(
            f"Shape mismatch:\n"
            f"Diffuse:  {diffuse_path} -> {y_img.shape}\n"
            f"Specular: {specular_path} -> {x_img.shape}"
        )

    h, w, _ = x_img.shape
    total_pixels = h * w
    n_samples = min(n_samples, total_pixels)

    indices = np.random.choice(total_pixels, size=n_samples, replace=False)

    x_flat = x_img.reshape(-1, 3)
    y_flat = y_img.reshape(-1, 3)

    rgb = x_flat[indices]

    ys = indices // w
    xs = indices % w
    ys_norm = ys / h
    xs_norm = xs / w

    X = np.column_stack([rgb, ys_norm, xs_norm])
    Y = y_flat[indices]

    return X, Y


def build_training_data(pairs, pixels_per_image=5000, max_total_samples=300000):
    X_list = []
    Y_list = []

    total = 0
    shuffled_pairs = pairs.copy()
    random.shuffle(shuffled_pairs)

    for i, (d_path, s_path) in enumerate(shuffled_pairs):
        if total >= max_total_samples:
            break

        remaining = max_total_samples - total
        cur_n = min(pixels_per_image, remaining)

        X, Y = sample_pixels_from_pair(d_path, s_path, n_samples=cur_n)
        X_list.append(X)
        Y_list.append(Y)
        total += len(X)

        print(f"[{i+1}/{len(shuffled_pairs)}] collected {total} samples")

    X_all = np.vstack(X_list)
    Y_all = np.vstack(Y_list)
    return X_all, Y_all


def split_pairs_by_ratio(all_pairs, train_ratio, val_ratio, test_ratio, seed=42):
    """
    Shuffle all pairs once, then split according to the provided ratios.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    train_ratio /= total_ratio
    val_ratio /= total_ratio
    test_ratio /= total_ratio

    shuffled = all_pairs.copy()
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))

    # make sure total count is preserved
    if n_train + n_val > n_total:
        n_val = n_total - n_train

    n_test = n_total - n_train - n_val

    train_pairs = shuffled[:n_train]
    val_pairs = shuffled[n_train:n_train + n_val]
    test_pairs = shuffled[n_train + n_val:]

    print("\nRe-split result:")
    print(f"Total pairs: {n_total}")
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Val pairs:   {len(val_pairs)}")
    print(f"Test pairs:  {len(test_pairs)}")

    return train_pairs, val_pairs, test_pairs


def save_split_lists(train_pairs, val_pairs, test_pairs, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    def write_list(pairs, out_path):
        with open(out_path, "w", encoding="utf-8") as f:
            for d_path, s_path in pairs:
                f.write(f"{d_path}\t{s_path}\n")

    write_list(train_pairs, os.path.join(save_dir, "train_pairs.txt"))
    write_list(val_pairs, os.path.join(save_dir, "val_pairs.txt"))
    write_list(test_pairs, os.path.join(save_dir, "test_pairs.txt"))

    print("\nSaved split file lists:")
    print(os.path.join(save_dir, "train_pairs.txt"))
    print(os.path.join(save_dir, "val_pairs.txt"))
    print(os.path.join(save_dir, "test_pairs.txt"))


def evaluate_on_pairs(model, pairs, save_predictions=False, save_dir=None):
    mse_list = []
    mae_list = []
    r2_list = []

    if save_predictions and save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    for i, (d_path, s_path) in enumerate(pairs):
        y_true = load_rgb_image(d_path)   # diffuse GT
        x_img = load_rgb_image(s_path)    # specular input

        h, w, _ = x_img.shape
        x_flat = x_img.reshape(-1, 3)

        ys = np.arange(h).repeat(w)
        xs = np.tile(np.arange(w), h)

        ys_norm = ys / h
        xs_norm = xs / w

        X_full = np.column_stack([x_flat, ys_norm, xs_norm])

        y_pred_flat = model.predict(X_full)
        y_pred_flat = np.clip(y_pred_flat, 0.0, 1.0)
        y_pred = y_pred_flat.reshape(h, w, 3)

        mse = mean_squared_error(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))
        mae = mean_absolute_error(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))
        r2 = r2_score(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))

        mse_list.append(mse)
        mae_list.append(mae)
        r2_list.append(r2)

        print(
            f"[{i+1}/{len(pairs)}] "
            f"{os.path.basename(s_path)} -> {os.path.basename(d_path)} | "
            f"MSE={mse:.6f}, MAE={mae:.6f}, R2={r2:.4f}"
        )

        if save_predictions and save_dir is not None:
            pred_img = (y_pred * 255.0).astype(np.uint8)
            pred_pil = Image.fromarray(pred_img)

            # use original specular input name for prediction file
            base = get_basename_no_ext(s_path)
            pred_pil.save(os.path.join(save_dir, f"{base}_pred.png"))

    metrics = {
        "mean_mse": float(np.mean(mse_list)),
        "mean_mae": float(np.mean(mae_list)),
        "mean_r2": float(np.mean(r2_list)),
    }

    print("\nOverall evaluation:")
    print(f"Mean MSE: {metrics['mean_mse']:.6f}")
    print(f"Mean MAE: {metrics['mean_mae']:.6f}")
    print(f"Mean R2 : {metrics['mean_r2']:.4f}")

    return metrics


# =========================
# Main
# =========================
if __name__ == "__main__":
    np.random.seed(random_state)
    random.seed(random_state)

    # 1) Build pairs from original train / val / test
    original_train_pairs = build_pair_list(train_diffuse_dir, train_specular_dir)
    original_val_pairs = build_pair_list(val_diffuse_dir, val_specular_dir)
    original_test_pairs = build_pair_list(test_diffuse_dir, test_specular_dir)

    if len(original_train_pairs) == 0 and len(original_val_pairs) == 0 and len(original_test_pairs) == 0:
        raise RuntimeError("No image pairs found in train/val/test.")

    # 2) Compute original split ratios
    n_train0 = len(original_train_pairs)
    n_val0 = len(original_val_pairs)
    n_test0 = len(original_test_pairs)
    n_total0 = n_train0 + n_val0 + n_test0

    train_ratio = n_train0 / n_total0
    val_ratio = n_val0 / n_total0
    test_ratio = n_test0 / n_total0

    print("\nOriginal split ratio:")
    print(f"Train: {n_train0}/{n_total0} = {train_ratio:.4f}")
    print(f"Val:   {n_val0}/{n_total0} = {val_ratio:.4f}")
    print(f"Test:  {n_test0}/{n_total0} = {test_ratio:.4f}")

    # 3) Merge all pairs
    all_pairs = original_train_pairs + original_val_pairs + original_test_pairs
    print(f"\nMerged total pairs: {len(all_pairs)}")

    # 4) Shuffle and re-split using the same overall ratio
    train_pairs, val_pairs, test_pairs = split_pairs_by_ratio(
        all_pairs,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=random_state
    )

    # save lists for reproducibility
    save_split_lists(train_pairs, val_pairs, test_pairs, output_dir)

    # 5) Build training matrix from new training split
    print("\nBuilding training samples from re-split training set...")
    X_train, Y_train = build_training_data(
        train_pairs,
        pixels_per_image=pixels_per_image,
        max_total_samples=max_total_samples
    )

    print("\nFinal training data shape:")
    print(f"X_train: {X_train.shape}")
    print(f"Y_train: {Y_train.shape}")

    # 6) Train model
    print("\nTraining Random Forest...")
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1
    )
    model.fit(X_train, Y_train)

    # 7) Save model
    model_path = os.path.join(output_dir, "random_forest_psd_resplit.joblib")
    joblib.dump(model, model_path)
    print(f"\nSaved model to: {model_path}")

    # 8) Validate on new validation split
    if len(val_pairs) > 0:
        print("\nEvaluating on new validation split...")
        val_pred_dir = os.path.join(output_dir, "val_predictions")
        val_metrics = evaluate_on_pairs(
            model,
            val_pairs,
            save_predictions=True,
            save_dir=val_pred_dir
        )
    else:
        val_metrics = None

    # 9) Test on new test split
    if len(test_pairs) > 0:
        print("\nEvaluating on new test split...")
        test_pred_dir = os.path.join(output_dir, "test_predictions")
        test_metrics = evaluate_on_pairs(
            model,
            test_pairs,
            save_predictions=True,
            save_dir=test_pred_dir
        )
    else:
        test_metrics = None

    # 10) Save summary
    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Original split counts:\n")
        f.write(f"train={n_train0}, val={n_val0}, test={n_test0}, total={n_total0}\n\n")

        f.write("Original split ratios:\n")
        f.write(f"train_ratio={train_ratio:.6f}\n")
        f.write(f"val_ratio={val_ratio:.6f}\n")
        f.write(f"test_ratio={test_ratio:.6f}\n\n")

        f.write("Re-split counts:\n")
        f.write(f"train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}\n\n")

        if val_metrics is not None:
            f.write("Validation metrics:\n")
            for k, v in val_metrics.items():
                f.write(f"{k}={v}\n")
            f.write("\n")

        if test_metrics is not None:
            f.write("Test metrics:\n")
            for k, v in test_metrics.items():
                f.write(f"{k}={v}\n")

    print(f"\nSaved summary to: {summary_path}")