import os
import json
import random
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.utils import save_image

from dataset_psd import PSDDataset
from model_unet_1 import UNet
from losses import L1SSIMLoss

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def save_preview(x, pred, y, epoch):
    os.makedirs("outputs/previews", exist_ok=True)
    save_image(x, f"outputs/previews/epoch_{epoch:03d}_input.png")
    save_image(pred, f"outputs/previews/epoch_{epoch:03d}_pred.png")
    save_image(y, f"outputs/previews/epoch_{epoch:03d}_target.png")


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

    print("\nDataset sizes:")
    print("Train set:", len(train_set))
    print("Val set:  ", len(val_set))

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, num_workers=4)

    model = UNet(in_channels=3, out_channels=3).to(device)
    criterion = L1SSIMLoss(alpha=0.8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 100
    best_val = float("inf")
    os.makedirs("checkpoints", exist_ok=True)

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

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                x = batch["input"].to(device)
                y = batch["target"].to(device)

                pred = model(x)
                loss, _, _ = criterion(pred, y)
                val_loss += loss.item()

                if i == 0 and ((epoch + 1) % 5 == 0):
                    save_preview(x[0], pred[0].clamp(0, 1), y[0], epoch + 1)

        val_loss /= len(val_loader)

        print(f"Epoch {epoch+1}: train={train_loss:.4f}, val={val_loss:.4f}")

        torch.save(model.state_dict(), "checkpoints/last.pth")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "checkpoints/best.pth")
            print("Saved best model.")

    print("\nFinished training.")
    print("Using split lists from: resplit_lists/")
    print("Best model: checkpoints/best.pth")


if __name__ == "__main__":
    train()