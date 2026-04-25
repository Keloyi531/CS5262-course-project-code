import os
import csv
import json
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from dataset_psd import PSDDataset
from model_unet_2 import UNetSmall


def tensor_to_numpy_img(tensor):
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    img = np.transpose(img, (1, 2, 0))
    return img


def compute_mse(pred, target):
    return F.mse_loss(pred, target).item()


def compute_psnr(pred_img, target_img):
    return peak_signal_noise_ratio(target_img, pred_img, data_range=1.0)


def compute_ssim(pred_img, target_img):
    return structural_similarity(
        target_img,
        pred_img,
        channel_axis=2,
        data_range=1.0
    )


def main():
    # -----------------------------
    # Config
    # -----------------------------
    test_pairs_path = "resplit_lists/test_pairs.json"
    checkpoint_path = "outputs_5fold_trainvalCV/fold_05/checkpoints/best.pth"

    output_dir = "outputs_5fold_trainvalCV/fold_05/fold_05_test_metrics"
    os.makedirs(output_dir, exist_ok=True)
    pred_dir = "outputs_5fold_trainvalCV/fold_05/fold_05_test_preds"
    os.makedirs(pred_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "test_metrics.csv")
    summary_path = os.path.join(output_dir, "summary.txt")

    image_size = (512, 768)   # must match train.py / test.py
    batch_size = 1
    num_workers = 0

    # -----------------------------
    # Device
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # Load pair list
    # -----------------------------
    if not os.path.exists(test_pairs_path):
        raise FileNotFoundError(f"Cannot find {test_pairs_path}")

    with open(test_pairs_path, "r", encoding="utf-8") as f:
        test_pairs = json.load(f)

    # -----------------------------
    # Dataset / Loader
    # -----------------------------
    test_set = PSDDataset(
        pair_list=test_pairs,
        image_size=image_size,
        augment=False
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    print(f"Number of test pairs: {len(test_set)}")

    # -----------------------------
    # Model
    # -----------------------------
    model = UNetSmall(in_channels=3, out_channels=3).to(device)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # -----------------------------
    # Evaluation
    # -----------------------------
    all_mse = []
    all_psnr = []
    all_ssim = []

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "MSE", "PSNR", "SSIM"])

        with torch.no_grad():
            for batch in test_loader:
                x = batch["input"].to(device)
                y = batch["target"].to(device)
                name = batch["name"][0]

                pred = model(x).clamp(0, 1)

                save_image(pred, os.path.join(pred_dir, name))

                mse_value = compute_mse(pred, y)

                pred_img = tensor_to_numpy_img(pred[0])
                target_img = tensor_to_numpy_img(y[0])

                psnr_value = compute_psnr(pred_img, target_img)
                ssim_value = compute_ssim(pred_img, target_img)

                all_mse.append(mse_value)
                all_psnr.append(psnr_value)
                all_ssim.append(ssim_value)

                writer.writerow([
                    name,
                    f"{mse_value:.8f}",
                    f"{psnr_value:.4f}",
                    f"{ssim_value:.6f}"
                ])

                print(
                    f"{name} | "
                    f"MSE: {mse_value:.8f}, "
                    f"PSNR: {psnr_value:.4f}, "
                    f"SSIM: {ssim_value:.6f}"
                )

    # -----------------------------
    # Summary
    # -----------------------------
    mean_mse = float(np.mean(all_mse)) if all_mse else 0.0
    mean_psnr = float(np.mean(all_psnr)) if all_psnr else 0.0
    mean_ssim = float(np.mean(all_ssim)) if all_ssim else 0.0

    std_mse = float(np.std(all_mse)) if all_mse else 0.0
    std_psnr = float(np.std(all_psnr)) if all_psnr else 0.0
    std_ssim = float(np.std(all_ssim)) if all_ssim else 0.0

    summary_text = (
        f"Test set size: {len(test_set)}\n"
        f"Average MSE  : {mean_mse:.8f} ± {std_mse:.8f}\n"
        f"Average PSNR : {mean_psnr:.4f} ± {std_psnr:.4f}\n"
        f"Average SSIM : {mean_ssim:.6f} ± {std_ssim:.6f}\n"
    )

    print("\n===== Test Summary =====")
    print(summary_text)

    with open(summary_path, "w") as f:
        f.write(summary_text)

    print(f"Saved per-image metrics to: {csv_path}")
    print(f"Saved summary to: {summary_path}")
    print(f"Saved predictions to: {pred_dir}")


if __name__ == "__main__":
    main()