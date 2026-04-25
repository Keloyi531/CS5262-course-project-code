import os
import json
import csv
import random
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.utils import save_image

from dataset_psd import PSDDataset
from model_unet_3 import UNetSmaller
from losses import L1SSIMLoss

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def save_preview(x, pred, y, epoch):
    os.makedirs("outputs/previews", exist_ok=True)
    save_image(x, f"outputs/previews/epoch_{epoch:03d}_input.png")
    save_image(pred, f"outputs/previews/epoch_{epoch:03d}_pred.png")
    save_image(y, f"outputs/previews/epoch_{epoch:03d}_target.png")


def save_loss_plot(train_losses, val_losses, out_path, test_loss=None):
    epochs = list(range(1, len(train_losses) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")

    if test_loss is not None:
        plt.axhline(y=test_loss, linestyle="--", label=f"Test Loss = {test_loss:.4f}")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def list_images(folder):
    return sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(IMG_EXTS)
    ])


def build_pair_list(specular_dir, diffuse_dir):
    spec_files = set(list_images(specular_dir))
    diff_files = set(list_images(diffuse_dir))
    common = sorted(spec_files.intersection(diff_files))

    pairs = []
    for name in common:
        pairs.append({
            "name": name,
            "spec_path": os.path.join(specular_dir, name),
            "diff_path": os.path.join(diffuse_dir, name)
        })

    print(f"Paired {len(pairs)} images")
    print("  Specular:", specular_dir)
    print("  Diffuse :", diffuse_dir)
    return pairs


def split_pairs_by_ratio(all_pairs, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    total_ratio = train_ratio + val_ratio + test_ratio
    train_ratio = train_ratio / total_ratio
    val_ratio = val_ratio / total_ratio
    test_ratio = test_ratio / total_ratio

    shuffled = all_pairs.copy()
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_pairs = shuffled[:n_train]
    val_pairs = shuffled[n_train:n_train + n_val]
    test_pairs = shuffled[n_train + n_val:]

    assert len(train_pairs) + len(val_pairs) + len(test_pairs) == n_total, \
        "Split size mismatch."

    return train_pairs, val_pairs, test_pairs


def save_split_lists(train_pairs, val_pairs, test_pairs, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "train_pairs.json"), "w", encoding="utf-8") as f:
        json.dump(train_pairs, f, indent=2)

    with open(os.path.join(out_dir, "val_pairs.json"), "w", encoding="utf-8") as f:
        json.dump(val_pairs, f, indent=2)

    with open(os.path.join(out_dir, "test_pairs.json"), "w", encoding="utf-8") as f:
        json.dump(test_pairs, f, indent=2)


def load_split_lists(split_dir):
    train_json = os.path.join(split_dir, "train_pairs.json")
    val_json = os.path.join(split_dir, "val_pairs.json")
    test_json = os.path.join(split_dir, "test_pairs.json")

    with open(train_json, "r", encoding="utf-8") as f:
        train_pairs = json.load(f)

    with open(val_json, "r", encoding="utf-8") as f:
        val_pairs = json.load(f)

    with open(test_json, "r", encoding="utf-8") as f:
        test_pairs = json.load(f)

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


def evaluate_loss(model, loader, criterion, device, save_first_preview=False, epoch=None):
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

            if save_first_preview and i == 0 and epoch is not None:
                save_preview(x[0], pred[0].clamp(0, 1), y[0], epoch)

    n = len(loader)
    if n == 0:
        return 0.0, 0.0, 0.0

    return total_loss / n, total_l1 / n, total_ssim / n


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # -------- original folders --------
    train_specular_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_specular"
    train_diffuse_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_diffuse"

    val_specular_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_specular"
    val_diffuse_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_diffuse"

    test_specular_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_specular"
    test_diffuse_dir = r"C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_diffuse"

    # -------- build original pair lists --------
    original_train_pairs = build_pair_list(train_specular_dir, train_diffuse_dir)
    original_val_pairs = build_pair_list(val_specular_dir, val_diffuse_dir)
    original_test_pairs = build_pair_list(test_specular_dir, test_diffuse_dir)

    n_train0 = len(original_train_pairs)
    n_val0 = len(original_val_pairs)
    n_test0 = len(original_test_pairs)
    n_total0 = n_train0 + n_val0 + n_test0

    if n_total0 == 0:
        raise RuntimeError("No matched image pairs found.")

    print("\nOriginal counts:")
    print(f"Train: {n_train0}")
    print(f"Val:   {n_val0}")
    print(f"Test:  {n_test0}")
    print(f"Total: {n_total0}")

    # -------- split handling --------
    split_dir = "resplit_lists"
    train_json = os.path.join(split_dir, "train_pairs.json")
    val_json = os.path.join(split_dir, "val_pairs.json")
    test_json = os.path.join(split_dir, "test_pairs.json")

    if os.path.exists(train_json) and os.path.exists(val_json) and os.path.exists(test_json):
        print("\nUsing existing split from resplit_lists/")
        train_pairs, val_pairs, test_pairs = load_split_lists(split_dir)
    else:
        print("\nNo existing split found. Creating new split...")

        all_pairs = original_train_pairs + original_val_pairs + original_test_pairs

        train_pairs, val_pairs, test_pairs = split_pairs_by_ratio(
            all_pairs,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            seed=seed
        )

        save_split_lists(train_pairs, val_pairs, test_pairs, split_dir)
        print("Saved new split to resplit_lists/")

    all_loaded_pairs = train_pairs + val_pairs + test_pairs

    print("\nCurrent split sizes:")
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Val pairs:   {len(val_pairs)}")
    print(f"Test pairs:  {len(test_pairs)}")
    print(f"Total pairs: {len(all_loaded_pairs)}")

    if len(all_loaded_pairs) > 0:
        print("\nCurrent ratio:")
        print(f"Train: {len(train_pairs)/len(all_loaded_pairs):.4f}")
        print(f"Val:   {len(val_pairs)/len(all_loaded_pairs):.4f}")
        print(f"Test:  {len(test_pairs)/len(all_loaded_pairs):.4f}")

    print("\nOrigin distribution inside current splits:")
    print("Train split origin counts:", count_origin(train_pairs))
    print("Val split origin counts:  ", count_origin(val_pairs))
    print("Test split origin counts: ", count_origin(test_pairs))

    # -------- datasets --------
    train_set = PSDDataset(
        pair_list=train_pairs,
        image_size=(512, 768),
        augment=False
    )
    val_set = PSDDataset(
        pair_list=val_pairs,
        image_size=(512, 768),
        augment=False
    )
    test_set = PSDDataset(
        pair_list=test_pairs,
        image_size=(512, 768),
        augment=False
    )

    print("\nDataset sizes:")
    print("Train set:", len(train_set))
    print("Val set:  ", len(val_set))
    print("Test set: ", len(test_set))

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=4, shuffle=False, num_workers=4)

    model = UNetSmaller(in_channels=3, out_channels=3).to(device)
    criterion = L1SSIMLoss(alpha=0.8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 100
    best_val = float("inf")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    loss_csv_path = os.path.join("outputs", "loss_curve.csv")
    test_summary_path = os.path.join("outputs", "test_loss_summary.txt")
    loss_plot_path = os.path.join("outputs", "loss_curve.png")

    train_losses = []
    val_losses = []

    with open(loss_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])

        for epoch in range(num_epochs):
            model.train()
            train_loss = 0.0

            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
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
                save_first_preview=((epoch + 1) % 5 == 0),
                epoch=(epoch + 1)
            )

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(
                f"Epoch {epoch+1}: "
                f"train={train_loss:.4f}, "
                f"val={val_loss:.4f}, "
                f"val_l1={val_l1:.4f}, "
                f"val_ssimloss={val_ssim:.4f}"
            )

            writer.writerow([epoch + 1, f"{train_loss:.6f}", f"{val_loss:.6f}"])

            torch.save(model.state_dict(), "checkpoints/last.pth")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), "checkpoints/best.pth")
                print("Saved best model.")

    print("\nFinished training.")
    print("Using split lists from: resplit_lists/")
    print("Best model: checkpoints/best.pth")
    print(f"Saved loss curve CSV to: {loss_csv_path}")

    # -------- final test loss using best model --------
    best_model = UNetSmaller(in_channels=3, out_channels=3).to(device)
    best_model.load_state_dict(torch.load("checkpoints/best.pth", map_location=device))

    test_loss, test_l1, test_ssim = evaluate_loss(
        best_model,
        test_loader,
        criterion,
        device,
        save_first_preview=False
    )

    summary_text = (
        f"Best model test loss summary\n"
        f"Test size      : {len(test_set)}\n"
        f"Total loss     : {test_loss:.6f}\n"
        f"L1 component   : {test_l1:.6f}\n"
        f"SSIM component : {test_ssim:.6f}\n"
    )

    print("\n===== Final Test Loss =====")
    print(summary_text)

    with open(test_summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"Saved test loss summary to: {test_summary_path}")

    save_loss_plot(train_losses, val_losses, loss_plot_path, test_loss=test_loss)
    print(f"Saved loss plot to: {loss_plot_path}")


if __name__ == "__main__":
    train()