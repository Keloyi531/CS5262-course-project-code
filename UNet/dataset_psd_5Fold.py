import os
import random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class PSDDataset(Dataset):
    def __init__(
        self,
        specular_dir=None,
        diffuse_dir=None,
        pair_list=None,
        image_size=(512, 768),
        augment=False,
        augmentation_config=None,
    ):
        self.specular_dir = specular_dir
        self.diffuse_dir = diffuse_dir
        self.augment = augment

        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        self.image_size = tuple(image_size)

        default_aug = {
            "hflip_prob": 0.5,
            "vflip_prob": 0.2,
            "rotate_prob": 0.5,
            "rotate_angles": [0, 90, 180, 270],
        }
        self.augmentation_config = default_aug if augmentation_config is None else {
            **default_aug,
            **augmentation_config,
        }

        self.resize = transforms.Resize(self.image_size)
        self.to_tensor = transforms.ToTensor()

        self.samples = []

        # Mode 1: use explicit pair list
        if pair_list is not None:
            for item in pair_list:
                self.samples.append({
                    "spec_path": item["spec_path"],
                    "diff_path": item["diff_path"],
                    "name": item["name"],
                })

        # Mode 2: use two folders and match common filenames
        else:
            if specular_dir is None or diffuse_dir is None:
                raise ValueError(
                    "Either pair_list or both specular_dir and diffuse_dir must be provided."
                )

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
                    "name": name,
                })

        self.files = [s["name"] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def _apply_geometric_augmentation(self, spec, diff):
        cfg = self.augmentation_config

        if random.random() < cfg["hflip_prob"]:
            spec = TF.hflip(spec)
            diff = TF.hflip(diff)

        if random.random() < cfg["vflip_prob"]:
            spec = TF.vflip(spec)
            diff = TF.vflip(diff)

        if random.random() < cfg["rotate_prob"]:
            angle = random.choice(cfg["rotate_angles"])
            spec = TF.rotate(spec, angle)
            diff = TF.rotate(diff, angle)

        return spec, diff

    def __getitem__(self, idx):
        item = self.samples[idx]

        spec = Image.open(item["spec_path"]).convert("RGB")
        diff = Image.open(item["diff_path"]).convert("RGB")

        if self.augment:
            spec, diff = self._apply_geometric_augmentation(spec, diff)

        spec = self.resize(spec)
        diff = self.resize(diff)

        spec = self.to_tensor(spec)
        diff = self.to_tensor(diff)

        return {
            "input": spec,
            "target": diff,
            "name": item["name"],
            "spec_path": item["spec_path"],
            "diff_path": item["diff_path"],
        }
