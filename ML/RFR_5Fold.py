import os
import json
import glob
import random
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib


# =========================
# User settings
# =========================
resplit_dir = r"C:\CondaCode\specular_highlight\repos\UNet\resplit_lists"

output_dir = r"C:\CondaCode\specular_highlight\output\ML\rdm_frst_rgrs_5fold"
os.makedirs(output_dir, exist_ok=True)

# how many pixels to sample per training image pair
pixels_per_image = 10000

# total cap for training samples to avoid huge memory use
max_total_samples = 1805000

# model parameters
n_estimators = 100
max_depth = 20
random_state = 42
n_jobs = -1

# CV settings
n_splits = 5
shuffle_cv = True

image_exts = ["*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG"]


# =========================
# Helper functions
# =========================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def get_basename_no_ext(path):
    return os.path.splitext(os.path.basename(path))[0]


def load_rgb_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float32) / 255.0

def load_pairs_from_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # keep exactly the same format as UNet scripts
    # each item should be:
    # {"name": ..., "spec_path": ..., "diff_path": ...}
    return data


def save_pairs_to_json(pairs, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)


def sample_pixels_from_pair(diffuse_path, specular_path, n_samples=5000, rng=None):
    """
    Input  = specular image
    Target = diffuse image
    Features = [R, G, B, y/H, x/W]
    """
    if rng is None:
        rng = np.random.default_rng()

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

    indices = rng.choice(total_pixels, size=n_samples, replace=False)

    x_flat = x_img.reshape(-1, 3)
    y_flat = y_img.reshape(-1, 3)

    rgb = x_flat[indices]

    ys = indices // w
    xs = indices % w
    ys_norm = ys / h
    xs_norm = xs / w

    X = np.column_stack([rgb, ys_norm, xs_norm]).astype(np.float32)
    Y = y_flat[indices].astype(np.float32)

    return X, Y


def build_training_data(pairs, pixels_per_image=5000, max_total_samples=300000, seed=42):
    X_list = []
    Y_list = []

    total = 0
    shuffled_pairs = pairs.copy()
    py_rng = random.Random(seed)
    py_rng.shuffle(shuffled_pairs)
    np_rng = np.random.default_rng(seed)

    for i, item in enumerate(shuffled_pairs):
        d_path = item["diff_path"]
        s_path = item["spec_path"]
        if total >= max_total_samples:
            break

        remaining = max_total_samples - total
        cur_n = min(pixels_per_image, remaining)

        X, Y = sample_pixels_from_pair(
            d_path,
            s_path,
            n_samples=cur_n,
            rng=np_rng
        )
        X_list.append(X)
        Y_list.append(Y)
        total += len(X)

        print(f"[{i+1}/{len(shuffled_pairs)}] collected {total} samples")

    if len(X_list) == 0:
        raise RuntimeError("No training samples were collected.")

    X_all = np.vstack(X_list)
    Y_all = np.vstack(Y_list)
    return X_all, Y_all


def predict_full_image(model, specular_path):
    x_img = load_rgb_image(specular_path)
    h, w, _ = x_img.shape
    x_flat = x_img.reshape(-1, 3)

    ys = np.arange(h).repeat(w)
    xs = np.tile(np.arange(w), h)

    ys_norm = ys / h
    xs_norm = xs / w

    X_full = np.column_stack([x_flat, ys_norm, xs_norm]).astype(np.float32)
    y_pred_flat = model.predict(X_full)
    y_pred_flat = np.clip(y_pred_flat, 0.0, 1.0)
    y_pred = y_pred_flat.reshape(h, w, 3)

    return y_pred


def evaluate_on_pairs(model, pairs, save_predictions=False, save_dir=None):
    mse_list = []
    mae_list = []
    r2_list = []
    per_image = []

    if save_predictions and save_dir is not None:
        ensure_dir(save_dir)

    for i, item in enumerate(pairs):
        d_path = item["diff_path"]
        s_path = item["spec_path"]
        y_true = load_rgb_image(d_path)
        y_pred = predict_full_image(model, s_path)

        mse = mean_squared_error(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))
        mae = mean_absolute_error(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))
        r2 = r2_score(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))

        mse_list.append(mse)
        mae_list.append(mae)
        r2_list.append(r2)

        item = {
            "index": i,
            "diffuse_path": d_path,
            "specular_path": s_path,
            "filename": os.path.basename(s_path),
            "mse": float(mse),
            "mae": float(mae),
            "r2": float(r2),
        }
        per_image.append(item)

        print(
            f"[{i+1}/{len(pairs)}] "
            f"{os.path.basename(s_path)} -> {os.path.basename(d_path)} | "
            f"MSE={mse:.6f}, MAE={mae:.6f}, R2={r2:.4f}"
        )

        if save_predictions and save_dir is not None:
            pred_img = (y_pred * 255.0).astype(np.uint8)
            pred_pil = Image.fromarray(pred_img)
            base = os.path.splitext(item.get("name", os.path.basename(s_path)))[0]
            pred_pil.save(os.path.join(save_dir, f"{base}_pred.png"))

    metrics = {
        "num_pairs": len(pairs),
        "mean_mse": float(np.mean(mse_list)) if mse_list else None,
        "mean_mae": float(np.mean(mae_list)) if mae_list else None,
        "mean_r2": float(np.mean(r2_list)) if r2_list else None,
        "per_image": per_image,
    }

    print("\nOverall evaluation:")
    print(f"Mean MSE: {metrics['mean_mse']:.6f}")
    print(f"Mean MAE: {metrics['mean_mae']:.6f}")
    print(f"Mean R2 : {metrics['mean_r2']:.4f}")

    return metrics


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# =========================
# Main
# =========================
if __name__ == "__main__":
    np.random.seed(random_state)
    random.seed(random_state)

    train_pairs_path = os.path.join(resplit_dir, "train_pairs.json")
    val_pairs_path = os.path.join(resplit_dir, "val_pairs.json")
    test_pairs_path = os.path.join(resplit_dir, "test_pairs.json")

    train_pairs = load_pairs_from_json(train_pairs_path)
    val_pairs = load_pairs_from_json(val_pairs_path)
    test_pairs = load_pairs_from_json(test_pairs_path)

    cv_pairs = train_pairs + val_pairs

    print("Loaded pair lists:")
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Val pairs:   {len(val_pairs)}")
    print(f"CV total:    {len(cv_pairs)}")
    print(f"Test pairs:  {len(test_pairs)} (kept untouched)")

    if len(cv_pairs) < n_splits:
        raise ValueError(
            f"Not enough train+val pairs ({len(cv_pairs)}) for {n_splits}-fold CV."
        )

    # save original lists for bookkeeping
    save_pairs_to_json(train_pairs, os.path.join(output_dir, "original_train_pairs.json"))
    save_pairs_to_json(val_pairs, os.path.join(output_dir, "original_val_pairs.json"))
    save_pairs_to_json(test_pairs, os.path.join(output_dir, "original_test_pairs.json"))

    kf = KFold(
        n_splits=n_splits,
        shuffle=shuffle_cv,
        random_state=random_state
    )

    all_fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(cv_pairs), start=1):
        print("\n" + "=" * 70)
        print(f"Fold {fold_idx}/{n_splits}")
        print("=" * 70)

        fold_dir = os.path.join(output_dir, f"fold_{fold_idx}")
        ensure_dir(fold_dir)

        fold_train_pairs = [cv_pairs[i] for i in train_idx]
        fold_val_pairs = [cv_pairs[i] for i in val_idx]

        print(f"Fold train pairs: {len(fold_train_pairs)}")
        print(f"Fold val pairs:   {len(fold_val_pairs)}")

        # save fold-specific pair lists
        save_pairs_to_json(fold_train_pairs, os.path.join(fold_dir, "train_pairs.json"))
        save_pairs_to_json(fold_val_pairs, os.path.join(fold_dir, "val_pairs.json"))

        # build training data
        print("\nBuilding training samples...")
        X_train, Y_train = build_training_data(
            fold_train_pairs,
            pixels_per_image=pixels_per_image,
            max_total_samples=max_total_samples,
            seed=random_state + fold_idx
        )

        print("\nFinal training data shape:")
        print(f"X_train: {X_train.shape}")
        print(f"Y_train: {Y_train.shape}")

        # train model
        print("\nTraining Random Forest...")
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=1
        )
        model.fit(X_train, Y_train)

        # save model
        model_path = os.path.join(fold_dir, f"random_forest_fold_{fold_idx}.joblib")
        joblib.dump(model, model_path)
        print(f"\nSaved model to: {model_path}")

        # validation
        print("\nEvaluating on fold validation set...")
        val_pred_dir = os.path.join(fold_dir, "val_predictions")
        val_metrics = evaluate_on_pairs(
            model,
            fold_val_pairs,
            save_predictions=True,
            save_dir=val_pred_dir
        )

        # save fold metrics
        fold_summary = {
            "fold": fold_idx,
            "num_train_pairs": len(fold_train_pairs),
            "num_val_pairs": len(fold_val_pairs),
            "pixels_per_image": pixels_per_image,
            "max_total_samples": max_total_samples,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "random_state": random_state,
            "val_metrics": {
                "num_pairs": val_metrics["num_pairs"],
                "mean_mse": val_metrics["mean_mse"],
                "mean_mae": val_metrics["mean_mae"],
                "mean_r2": val_metrics["mean_r2"],
            }
        }

        save_json(val_metrics, os.path.join(fold_dir, "val_metrics.json"))
        save_json(fold_summary, os.path.join(fold_dir, "fold_summary.json"))

        with open(os.path.join(fold_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(f"Fold {fold_idx}\n")
            f.write(f"num_train_pairs={len(fold_train_pairs)}\n")
            f.write(f"num_val_pairs={len(fold_val_pairs)}\n")
            f.write(f"pixels_per_image={pixels_per_image}\n")
            f.write(f"max_total_samples={max_total_samples}\n")
            f.write(f"n_estimators={n_estimators}\n")
            f.write(f"max_depth={max_depth}\n")
            f.write(f"random_state={random_state}\n\n")
            f.write("Validation metrics:\n")
            f.write(f"mean_mse={val_metrics['mean_mse']}\n")
            f.write(f"mean_mae={val_metrics['mean_mae']}\n")
            f.write(f"mean_r2={val_metrics['mean_r2']}\n")

        all_fold_results.append(fold_summary)

    # overall CV summary
    cv_mse = [x["val_metrics"]["mean_mse"] for x in all_fold_results]
    cv_mae = [x["val_metrics"]["mean_mae"] for x in all_fold_results]
    cv_r2 = [x["val_metrics"]["mean_r2"] for x in all_fold_results]

    cv_summary = {
        "n_splits": n_splits,
        "cv_pairs_total": len(cv_pairs),
        "test_pairs_total": len(test_pairs),
        "folds": all_fold_results,
        "mean_val_mse_across_folds": float(np.mean(cv_mse)),
        "std_val_mse_across_folds": float(np.std(cv_mse)),
        "mean_val_mae_across_folds": float(np.mean(cv_mae)),
        "std_val_mae_across_folds": float(np.std(cv_mae)),
        "mean_val_r2_across_folds": float(np.mean(cv_r2)),
        "std_val_r2_across_folds": float(np.std(cv_r2)),
    }

    save_json(cv_summary, os.path.join(output_dir, "cv_summary.json"))

    with open(os.path.join(output_dir, "cv_summary.txt"), "w", encoding="utf-8") as f:
        f.write("5-Fold Cross Validation Summary\n")
        f.write(f"cv_pairs_total={len(cv_pairs)}\n")
        f.write(f"test_pairs_total={len(test_pairs)}\n\n")
        for item in all_fold_results:
            f.write(f"Fold {item['fold']}:\n")
            f.write(f"  num_train_pairs={item['num_train_pairs']}\n")
            f.write(f"  num_val_pairs={item['num_val_pairs']}\n")
            f.write(f"  mean_mse={item['val_metrics']['mean_mse']}\n")
            f.write(f"  mean_mae={item['val_metrics']['mean_mae']}\n")
            f.write(f"  mean_r2={item['val_metrics']['mean_r2']}\n\n")

        f.write("Across folds:\n")
        f.write(f"mean_val_mse={cv_summary['mean_val_mse_across_folds']}\n")
        f.write(f"std_val_mse={cv_summary['std_val_mse_across_folds']}\n")
        f.write(f"mean_val_mae={cv_summary['mean_val_mae_across_folds']}\n")
        f.write(f"std_val_mae={cv_summary['std_val_mae_across_folds']}\n")
        f.write(f"mean_val_r2={cv_summary['mean_val_r2_across_folds']}\n")
        f.write(f"std_val_r2={cv_summary['std_val_r2_across_folds']}\n")

    print("\nDone. Saved overall CV summary to:")
    print(os.path.join(output_dir, "cv_summary.json"))