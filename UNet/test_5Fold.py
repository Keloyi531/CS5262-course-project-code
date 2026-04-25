import os
import json
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from dataset_psd import PSDDataset
from model_unet_2 import UNetSmall


def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_pairs_path = "resplit_lists/test_pairs.json"
    if not os.path.exists(test_pairs_path):
        raise FileNotFoundError(
            "Cannot find resplit_lists/test_pairs.json. "
            "Please run train.py first to generate the re-split lists."
        )

    with open(test_pairs_path, "r", encoding="utf-8") as f:
        test_pairs = json.load(f)

    test_set = PSDDataset(
        pair_list=test_pairs,
        image_size=(512, 768)
    )

    print("Number of re-split test pairs:", len(test_set))
    if len(test_set) > 0:
        print("First few files:", test_set.files[:5])
    else:
        print("No matched pairs found.")

    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

    model = UNetSmall(in_channels=3, out_channels=3).to(device)
    model.load_state_dict(torch.load("outputs_5fold_trainvalCV/fold_05/checkpoints/best.pth", map_location=device))
    model.eval()

    save_dir="outputs_5fold_trainvalCV/fold_05/fold_05_test_preds"
    os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for batch in test_loader:
            x = batch["input"].to(device)
            name = batch["name"][0]

            pred = model(x).clamp(0, 1)
            save_image(pred, os.path.join(save_dir, name))

    print(f"Saved predictions to {save_dir}")


if __name__ == "__main__":
    test()