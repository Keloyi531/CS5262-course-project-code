import os
import json
import csv
import random

import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.utils import save_image
from sklearn.model_selection import KFold

from dataset_psd_5Fold import PSDDataset
from model_unet_2 import UNetSmall
from losses import L1SSIMLoss


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_resplit_lists(split_dir="resplit_lists"):
    train_json = os.path.join(split_dir, "train_pairs.json")
    val_json = os.path.join(split_dir, "val_pairs.json")
    test_json = os.path.join(split_dir, "test_pairs.json")

    if not (os.path.exists(train_json) and os.path.exists(val_json) and os.path.exists(test_json)):
        raise FileNotFoundError(
            f"Cannot find train/val/test json files in {split_dir}. "
            f"Please make sure resplit_lists already exists."
        )

    train_pairs = load_json(train_json)
    val_pairs = load_json(val_json)
    test_pairs = load_json(test_json)
    return train_pairs, val_pairs, test_pairs


def count_origin(pairs):
    counts = {"train_origin": 0, "val_origin": 0, "test_origin": 0}
    for p in pairs:
        spec_path = p["spec_path"]
        if "PSD_Train" in spec_path:
            counts["train_origin"] += 1
        elif "PSD_val" in spec_path:
            counts["val_origin"] += 1
        elif "PSD_Test" in spec_path:
            counts["test_origin"] += 1
    return counts


def save_preview(x, pred, y, out_dir, epoch):
    os.makedirs(out_dir, exist_ok=True)
    save_image(x, os.path.join(out_dir, f"epoch_{epoch:03d}_input.png"))
    save_image(pred, os.path.join(out_dir, f"epoch_{epoch:03d}_pred.png"))
    save_image(y, os.path.join(out_dir, f"epoch_{epoch:03d}_target.png"))


def save_loss_plot(train_losses, val_losses, out_path):
    epochs = list(range(1, len(train_losses) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def evaluate_loss(model, loader, criterion, device, preview_dir=None, epoch=None):
    model.eval()
    total_loss = 0.0
    total_l1 = 0.0
    total_ssim = 0.0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            x = batch["input"].to(device)
            y = batch["target"].to(device)

            pred = model(x)
            loss, l1_value, ssim_value = criterion(pred, y)

            total_loss += loss.item()
            total_l1 += l1_value
            total_ssim += ssim_value

            if preview_dir is not None and epoch is not None and i == 0:
                save_preview(
                    x[0],
                    pred[0].clamp(0, 1),
                    y[0],
                    preview_dir,
                    epoch
                )

    n = len(loader)
    if n == 0:
        return 0.0, 0.0, 0.0

    return total_loss / n, total_l1 / n, total_ssim / n


def train_one_fold(
    fold_id,
    fold_train_pairs,
    fold_val_pairs,
    device,
    config,
    root_output_dir
):
    fold_name = f"fold_{fold_id:02d}"
    fold_dir = os.path.join(root_output_dir, fold_name)
    ckpt_dir = os.path.join(fold_dir, "checkpoints")
    preview_dir = os.path.join(fold_dir, "previews")

    os.makedirs(fold_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    # save split lists for this fold
    save_json(fold_train_pairs, os.path.join(fold_dir, "train_pairs.json"))
    save_json(fold_val_pairs, os.path.join(fold_dir, "val_pairs.json"))

    fold_metadata = {
        "fold": fold_id,
        "train_size": len(fold_train_pairs),
        "val_size": len(fold_val_pairs),
        "train_origin_distribution": count_origin(fold_train_pairs),
        "val_origin_distribution": count_origin(fold_val_pairs),
        "config": config,
    }
    save_json(fold_metadata, os.path.join(fold_dir, "fold_metadata.json"))

    # datasets
    train_set = PSDDataset(
        pair_list=fold_train_pairs,
        image_size=config["image_size"],
        augment=True
    )
    val_set = PSDDataset(
        pair_list=fold_val_pairs,
        image_size=config["image_size"],
        augment=False
    )

    train_loader = DataLoader(
        train_set,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"]
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"]
    )

    # fresh model for each fold
    model = UNetSmall(in_channels=3, out_channels=3).to(device)
    criterion = L1SSIMLoss(alpha=config["alpha"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    num_epochs = config["num_epochs"]
    best_val = float("inf")
    best_epoch = -1

    train_losses = []
    val_losses = []

    loss_csv_path = os.path.join(fold_dir, "loss_curve.csv")
    loss_plot_path = os.path.join(fold_dir, "loss_curve.png")
    summary_json_path = os.path.join(fold_dir, "fold_summary.json")
    summary_txt_path = os.path.join(fold_dir, "fold_summary.txt")

    with open(loss_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_l1", "val_ssimloss"])

        for epoch in range(num_epochs):
            model.train()
            train_loss = 0.0

            for batch in tqdm(train_loader, desc=f"Fold {fold_id} | Epoch {epoch+1}/{num_epochs}"):
                x = batch["input"].to(device)
                y = batch["target"].to(device)

                pred = model(x)
                loss, _, _ = criterion(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)

            val_loss, val_l1, val_ssim = evaluate_loss(
                model,
                val_loader,
                criterion,
                device,
                preview_dir=preview_dir if ((epoch + 1) % config["preview_every"] == 0) else None,
                epoch=(epoch + 1) if ((epoch + 1) % config["preview_every"] == 0) else None
            )

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(
                f"[Fold {fold_id}] Epoch {epoch+1}: "
                f"train={train_loss:.6f}, "
                f"val={val_loss:.6f}, "
                f"val_l1={val_l1:.6f}, "
                f"val_ssimloss={val_ssim:.6f}"
            )

            writer.writerow([
                epoch + 1,
                f"{train_loss:.8f}",
                f"{val_loss:.8f}",
                f"{val_l1:.8f}",
                f"{val_ssim:.8f}",
            ])

            torch.save(model.state_dict(), os.path.join(ckpt_dir, "last.pth"))

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch + 1
                torch.save(model.state_dict(), os.path.join(ckpt_dir, "best.pth"))
                print(f"[Fold {fold_id}] Saved best model at epoch {best_epoch}.")

    save_loss_plot(train_losses, val_losses, loss_plot_path)

    fold_summary = {
        "fold": fold_id,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_val_loss": val_losses[-1] if val_losses else None,
        "num_epochs": num_epochs,
        "train_size": len(fold_train_pairs),
        "val_size": len(fold_val_pairs),
        "checkpoint_best": os.path.join(ckpt_dir, "best.pth"),
        "checkpoint_last": os.path.join(ckpt_dir, "last.pth"),
        "loss_csv": loss_csv_path,
        "loss_plot": loss_plot_path,
    }

    save_json(fold_summary, summary_json_path)

    summary_text = (
        f"Fold {fold_id} summary\n"
        f"Train size      : {len(fold_train_pairs)}\n"
        f"Val size        : {len(fold_val_pairs)}\n"
        f"Best epoch      : {best_epoch}\n"
        f"Best val loss   : {best_val:.8f}\n"
        f"Final train loss: {train_losses[-1]:.8f}\n"
        f"Final val loss  : {val_losses[-1]:.8f}\n"
    )
    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"\n[Fold {fold_id}] Finished.")
    print(summary_text)

    return fold_summary


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)

    config = {
        "seed": 42,
        "n_splits": 5,
        "image_size": (512, 768),
        "batch_size": 4,
        "num_workers": 4,
        "num_epochs": 100,
        "lr": 1e-4,
        "alpha": 0.5,
        "preview_every": 5,
        "cv_source": "resplit_lists/train_pairs.json + resplit_lists/val_pairs.json",
        "untouched_test": "resplit_lists/test_pairs.json",
        "augmentation_train_only": True,
        "augmentations": [
            "random horizontal flip",
            "random vertical flip",
            "random rotation from [0, 90, 180, 270]"
        ]
    }

    root_output_dir = "outputs_5fold_trainvalCV"
    os.makedirs(root_output_dir, exist_ok=True)

    # load existing resplit lists
    train_pairs, val_pairs, test_pairs = load_resplit_lists("resplit_lists")

    cv_pairs = train_pairs + val_pairs

    if len(cv_pairs) == 0:
        raise RuntimeError("No pairs found in train+val for cross-validation.")

    print("===== 5-Fold CV on train+val only =====")
    print(f"Train pairs from resplit_lists: {len(train_pairs)}")
    print(f"Val pairs from resplit_lists:   {len(val_pairs)}")
    print(f"CV pool size:                   {len(cv_pairs)}")
    print(f"Untouched test size:            {len(test_pairs)}")

    dataset_overview = {
        "train_pairs_count": len(train_pairs),
        "val_pairs_count": len(val_pairs),
        "cv_pairs_count": len(cv_pairs),
        "untouched_test_count": len(test_pairs),
        "train_origin_distribution": count_origin(train_pairs),
        "val_origin_distribution": count_origin(val_pairs),
        "cv_origin_distribution": count_origin(cv_pairs),
        "untouched_test_origin_distribution": count_origin(test_pairs),
    }

    save_json(config, os.path.join(root_output_dir, "run_config.json"))
    save_json(dataset_overview, os.path.join(root_output_dir, "dataset_overview.json"))
    save_json(cv_pairs, os.path.join(root_output_dir, "cv_pairs.json"))
    save_json(test_pairs, os.path.join(root_output_dir, "untouched_test_pairs.json"))

    kf = KFold(
        n_splits=config["n_splits"],
        shuffle=True,
        random_state=config["seed"]
    )

    fold_summaries = []

    for fold_id, (train_idx, val_idx) in enumerate(kf.split(cv_pairs), start=1):
        fold_train_pairs = [cv_pairs[i] for i in train_idx]
        fold_val_pairs = [cv_pairs[i] for i in val_idx]

        fold_summary = train_one_fold(
            fold_id=fold_id,
            fold_train_pairs=fold_train_pairs,
            fold_val_pairs=fold_val_pairs,
            device=device,
            config=config,
            root_output_dir=root_output_dir
        )
        fold_summaries.append(fold_summary)

    # overall summary
    best_vals = [x["best_val_loss"] for x in fold_summaries]
    best_epochs = [x["best_epoch"] for x in fold_summaries]

    mean_best_val = sum(best_vals) / len(best_vals)
    std_best_val = (sum((x - mean_best_val) ** 2 for x in best_vals) / len(best_vals)) ** 0.5

    crossval_summary_csv = os.path.join(root_output_dir, "crossval_summary.csv")
    with open(crossval_summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "best_epoch", "best_val_loss"])
        for x in fold_summaries:
            writer.writerow([x["fold"], x["best_epoch"], f"{x['best_val_loss']:.8f}"])

    crossval_summary = {
        "n_splits": config["n_splits"],
        "cv_pool_size": len(cv_pairs),
        "untouched_test_size": len(test_pairs),
        "fold_results": fold_summaries,
        "mean_best_val_loss": mean_best_val,
        "std_best_val_loss": std_best_val,
        "best_epochs": best_epochs,
    }

    save_json(crossval_summary, os.path.join(root_output_dir, "crossval_summary.json"))

    summary_text = (
        "===== Cross-Validation Summary =====\n"
        f"CV source (train+val only): {config['cv_source']}\n"
        f"Untouched test set        : {config['untouched_test']}\n"
        f"Number of folds           : {config['n_splits']}\n"
        f"CV pool size              : {len(cv_pairs)}\n"
        f"Untouched test size       : {len(test_pairs)}\n"
        f"Mean best val loss        : {mean_best_val:.8f}\n"
        f"Std best val loss         : {std_best_val:.8f}\n"
        f"Best epochs               : {best_epochs}\n"
    )

    with open(os.path.join(root_output_dir, "crossval_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"Saved CV outputs to: {root_output_dir}")
    print("Note: resplit_lists/test_pairs.json was not used in any fold.")


if __name__ == "__main__":
    main()