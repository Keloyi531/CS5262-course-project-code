import os
import json


# =========================
# User settings
# =========================
model_root = r"C:\CondaCode\specular_highlight\output\ML\rdm_frst_rgrs_5fold"
cv_summary_path = os.path.join(model_root, "cv_summary.json")
test_summary_path = os.path.join(model_root, "test_results", "test_summary.json")
output_report_path = os.path.join(model_root, "final_metrics_report.txt")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt(x, digits=6):
    if x is None:
        return "None"
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


if __name__ == "__main__":
    if not os.path.exists(cv_summary_path):
        raise FileNotFoundError(f"Missing CV summary: {cv_summary_path}")

    if not os.path.exists(test_summary_path):
        raise FileNotFoundError(f"Missing test summary: {test_summary_path}")

    cv_summary = load_json(cv_summary_path)
    test_summary = load_json(test_summary_path)

    lines = []
    lines.append("Random Forest Regressor - 5 Fold CV Final Report")
    lines.append("=" * 60)
    lines.append("")

    # -------------------------
    # CV summary
    # -------------------------
    lines.append("Cross-validation on train + val:")
    lines.append(f"CV pairs total: {cv_summary.get('cv_pairs_total', 'N/A')}")
    lines.append(f"Number of folds: {cv_summary.get('n_splits', 'N/A')}")
    lines.append(f"Mean val MSE: {fmt(cv_summary.get('mean_val_mse_across_folds'))}")
    lines.append(f"Std  val MSE: {fmt(cv_summary.get('std_val_mse_across_folds'))}")
    lines.append(f"Mean val MAE: {fmt(cv_summary.get('mean_val_mae_across_folds'))}")
    lines.append(f"Std  val MAE: {fmt(cv_summary.get('std_val_mae_across_folds'))}")
    lines.append(f"Mean val R2 : {fmt(cv_summary.get('mean_val_r2_across_folds'))}")
    lines.append(f"Std  val R2 : {fmt(cv_summary.get('std_val_r2_across_folds'))}")
    lines.append("")

    # -------------------------
    # Test summary
    # -------------------------
    lines.append("Untouched test set evaluation:")
    lines.append(f"Test pairs total: {test_summary.get('num_test_pairs', 'N/A')}")
    lines.append(f"Models tested: {test_summary.get('num_models_tested', 'N/A')}")
    lines.append(f"Mean test MSE: {fmt(test_summary.get('mean_test_mse_across_folds'))}")
    lines.append(f"Std  test MSE: {fmt(test_summary.get('std_test_mse_across_folds'))}")
    lines.append(f"Mean test MAE: {fmt(test_summary.get('mean_test_mae_across_folds'))}")
    lines.append(f"Std  test MAE: {fmt(test_summary.get('std_test_mae_across_folds'))}")
    lines.append(f"Mean test R2 : {fmt(test_summary.get('mean_test_r2_across_folds'))}")
    lines.append(f"Std  test R2 : {fmt(test_summary.get('std_test_r2_across_folds'))}")
    lines.append("")

    # -------------------------
    # Per-fold validation results
    # -------------------------
    lines.append("Per-fold validation results:")
    cv_folds = cv_summary.get("folds", [])
    if len(cv_folds) == 0:
        lines.append("  No fold validation results found.")
    else:
        for fold_info in cv_folds:
            fold = fold_info.get("fold", "N/A")
            vm = fold_info.get("val_metrics", {})
            lines.append(
                f"  Fold {fold}: "
                f"MSE={fmt(vm.get('mean_mse'))}, "
                f"MAE={fmt(vm.get('mean_mae'))}, "
                f"R2={fmt(vm.get('mean_r2'))}"
            )

    lines.append("")

    # -------------------------
    # Per-fold test results
    # -------------------------
    lines.append("Per-fold test results:")
    test_folds = test_summary.get("fold_results", [])
    if len(test_folds) == 0:
        lines.append("  No fold test results found.")
    else:
        for fold_info in test_folds:
            fold = fold_info.get("fold", "N/A")
            tm = fold_info.get("test_metrics", {})
            lines.append(
                f"  Fold {fold}: "
                f"MSE={fmt(tm.get('mean_mse'))}, "
                f"MAE={fmt(tm.get('mean_mae'))}, "
                f"R2={fmt(tm.get('mean_r2'))}"
            )

    report = "\n".join(lines)

    print(report)

    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print("\nSaved final report to:")
    print(output_report_path)