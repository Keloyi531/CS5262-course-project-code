import os
import random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class PSDDataset(Dataset):
    def __init__(
        self,
        specular_dir=None,
        diffuse_dir=None,
        pair_list=None,
        image_size=(512, 768),
        augment=False
    ):
        self.specular_dir = specular_dir
        self.diffuse_dir = diffuse_dir
        self.augment = augment

        if isinstance(image_size, int):
            image_size = (image_size, image_size)

        self.img_tf = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
        ])

        self.samples = []

        # Mode 1: use explicit pair list
        if pair_list is not None:
            for item in pair_list:
                self.samples.append({
                    "spec_path": item["spec_path"],
                    "diff_path": item["diff_path"],
                    "name": item["name"]
                })

        # Mode 2: use two folders and match common filenames
        else:
            if specular_dir is None or diffuse_dir is None:
                raise ValueError("Either pair_list or both specular_dir and diffuse_dir must be provided.")

            spec_files = sorted([
                f for f in os.listdir(specular_dir)
                if f.lower().endswith(IMG_EXTS)
            ])
            diff_files = sorted([
                f for f in os.listdir(diffuse_dir)
                if f.lower().endswith(IMG_EXTS)
            ])

            common = sorted(list(set(spec_files).intersection(set(diff_files))))

            for name in common:
                self.samples.append({
                    "spec_path": os.path.join(specular_dir, name),
                    "diff_path": os.path.join(diffuse_dir, name),
                    "name": name
                })

        self.files = [s["name"] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        spec = Image.open(item["spec_path"]).convert("RGB")
        diff = Image.open(item["diff_path"]).convert("RGB")

        spec = self.img_tf(spec)
        diff = self.img_tf(diff)

        return {
            "input": spec,
            "target": diff,
            "name": item["name"]
        }