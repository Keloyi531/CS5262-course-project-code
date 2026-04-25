import os
import json
import numpy as np
from PIL import Image
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib


# =========================
# Paths
# =========================
resplit_dir = r"C:\CondaCode\specular_highlight\repos\UNet\resplit_lists"
model_root = "output/rdm_frst_rgrs_5fold"

output_dir = os.path.join(model_root, "test_results")
os.makedirs(output_dir, exist_ok=True)

n_splits = 5
save_predictions = True


# =========================
# Helper functions
# =========================
def load_pairs_from_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_rgb_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float32) / 255.0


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


def evaluate_on_pairs(model, pairs, save_dir=None):
    mse_list = []
    mae_list = []
    r2_list = []
    per_image = []

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    for i, pair in enumerate(pairs):
        name = pair.get("name", os.path.basename(pair["spec_path"]))
        spec_path = pair["spec_path"]
        diff_path = pair["diff_path"]

        y_true = load_rgb_image(diff_path)
        y_pred = predict_full_image(model, spec_path)

        mse = mean_squared_error(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))
        mae = mean_absolute_error(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))
        r2 = r2_score(y_true.reshape(-1, 3), y_pred.reshape(-1, 3))

        mse_list.append(mse)
        mae_list.append(mae)
        r2_list.append(r2)

        per_image.append({
            "index": i,
            "name": name,
            "spec_path": spec_path,
            "diff_path": diff_path,
            "mse": float(mse),
            "mae": float(mae),
            "r2": float(r2),
        })

        print(
            f"[{i + 1}/{len(pairs)}] {name} | "
            f"MSE={mse:.6f}, MAE={mae:.6f}, R2={r2:.4f}"
        )

        if save_dir is not None:
            pred_img = (y_pred * 255.0).astype(np.uint8)
            base = os.path.splitext(name)[0]
            Image.fromarray(pred_img).save(
                os.path.join(save_dir, f"{base}_pred.png")
            )

    return {
        "num_pairs": len(pairs),
        "mean_mse": float(np.mean(mse_list)) if mse_list else None,
        "std_mse": float(np.std(mse_list)) if mse_list else None,
        "mean_mae": float(np.mean(mae_list)) if mae_list else None,
        "std_mae": float(np.std(mae_list)) if mae_list else None,
        "mean_r2": float(np.mean(r2_list)) if r2_list else None,
        "std_r2": float(np.std(r2_list)) if r2_list else None,
        "per_image": per_image,
    }


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# =========================
# Main
# =========================
if __name__ == "__main__":
    test_pairs_path = os.path.join(resplit_dir, "test_pairs.json")

    if not os.path.exists(test_pairs_path):
        raise FileNotFoundError(f"Cannot find test pairs: {test_pairs_path}")

    test_pairs = load_pairs_from_json(test_pairs_path)
    print(f"Loaded untouched test pairs: {len(test_pairs)}")

    all_fold_results = []

    for fold_idx in range(1, n_splits + 1):
        fold_dir = os.path.join(model_root, f"fold_{fold_idx}")
        model_path = os.path.join(fold_dir, f"random_forest_fold_{fold_idx}.joblib")

        if not os.path.exists(model_path):
            print(f"Skipping fold {fold_idx}: model not found -> {model_path}")
            continue

        print("\n" + "=" * 70)
        print(f"Testing Fold {fold_idx}")
        print("=" * 70)

        model = joblib.load(model_path)

        pred_dir = None
        if save_predictions:
            pred_dir = os.path.join(output_dir, f"fold_{fold_idx}_test_predictions")

        test_metrics = evaluate_on_pairs(
            model=model,
            pairs=test_pairs,
            save_dir=pred_dir
        )

        save_json(
            test_metrics,
            os.path.join(output_dir, f"fold_{fold_idx}_test_metrics.json")
        )

        fold_summary = {
            "fold": fold_idx,
            "model_path": model_path,
            "test_metrics": {
                "num_pairs": test_metrics["num_pairs"],
                "mean_mse": test_metrics["mean_mse"],
                "std_mse": test_metrics["std_mse"],
                "mean_mae": test_metrics["mean_mae"],
                "std_mae": test_metrics["std_mae"],
                "mean_r2": test_metrics["mean_r2"],
                "std_r2": test_metrics["std_r2"],
            }
        }

        all_fold_results.append(fold_summary)

    if len(all_fold_results) == 0:
        raise RuntimeError("No fold models were found. Please check model_root and fold folders.")

    mse_vals = [x["test_metrics"]["mean_mse"] for x in all_fold_results]
    mae_vals = [x["test_metrics"]["mean_mae"] for x in all_fold_results]
    r2_vals = [x["test_metrics"]["mean_r2"] for x in all_fold_results]

    summary = {
        "num_test_pairs": len(test_pairs),
        "num_models_tested": len(all_fold_results),
        "fold_results": all_fold_results,
        "mean_test_mse_across_folds": float(np.mean(mse_vals)),
        "std_test_mse_across_folds": float(np.std(mse_vals)),
        "mean_test_mae_across_folds": float(np.mean(mae_vals)),
        "std_test_mae_across_folds": float(np.std(mae_vals)),
        "mean_test_r2_across_folds": float(np.mean(r2_vals)),
        "std_test_r2_across_folds": float(np.std(r2_vals)),
    }

    save_json(summary, os.path.join(output_dir, "test_summary.json"))

    with open(os.path.join(output_dir, "test_summary.txt"), "w", encoding="utf-8") as f:
        f.write("Random Forest 5-Fold Test Summary\n")
        f.write(f"Untouched test pairs: {summary['num_test_pairs']}\n")
        f.write(f"Models tested: {summary['num_models_tested']}\n\n")

        for item in all_fold_results:
            f.write(f"Fold {item['fold']}:\n")
            f.write(f"  Mean MSE: {item['test_metrics']['mean_mse']}\n")
            f.write(f"  Mean MAE: {item['test_metrics']['mean_mae']}\n")
            f.write(f"  Mean R2 : {item['test_metrics']['mean_r2']}\n\n")

        f.write("Across folds:\n")
        f.write(f"Mean test MSE: {summary['mean_test_mse_across_folds']}\n")
        f.write(f"Std test MSE : {summary['std_test_mse_across_folds']}\n")
        f.write(f"Mean test MAE: {summary['mean_test_mae_across_folds']}\n")
        f.write(f"Std test MAE : {summary['std_test_mae_across_folds']}\n")
        f.write(f"Mean test R2 : {summary['mean_test_r2_across_folds']}\n")
        f.write(f"Std test R2  : {summary['std_test_r2_across_folds']}\n")

    print("\nDone.")
    print(f"Saved test summary to: {os.path.join(output_dir, 'test_summary.json')}")