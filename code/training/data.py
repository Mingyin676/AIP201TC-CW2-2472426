"""Read the supplied Oxford annotations and apply the same image transform everywhere."""
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

SEED = 201
NUM_CLASSES = 37
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Pet:
    image_id: str
    label: int
    species: str


def resize_image(image):
    image = image.convert("RGB")
    width, height = image.size
    if width <= height:
        size = (256, int(256 * height / width))
    else:
        size = (int(256 * width / height), 256)
    return image.resize(size, Image.Resampling.BILINEAR)


def center_crop(image):
    image = resize_image(image)
    left, top = (round((length - 224) / 2) for length in image.size)
    return image.crop((left, top, left + 224, top + 224))


def normalize(crop):
    pixels = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float().div_(255)
    return (pixels - pixels.new_tensor(MEAN)[:, None, None]) / pixels.new_tensor(STD)[:, None, None]


def preprocess(image):
    return normalize(center_crop(image))


def locate(root, name, marker):
    for folder in (root / (name + ".tar") / name, root / name):
        if (folder / marker).is_file():
            return folder
    raise FileNotFoundError(
        f"Expected {root / name / marker} or {root / (name + '.tar') / name / marker}. "
        f"Fully extract {name}.tar.gz, including any inner .tar archive, or set --data-root. See README.md."
    )


def read_lists(root):
    annotation_dir = locate(root, "annotations", "trainval.txt")
    classes = {}
    seen = set()

    def read_file(name):
        rows = []
        for line in (annotation_dir / name).read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            stem, class_id, species_id, _ = line.split()
            label = int(class_id) - 1
            breed = stem.rsplit("_", 1)[0].replace("_", " ").title()
            if stem in seen or not 0 <= label < NUM_CLASSES or classes.setdefault(label, breed) != breed:
                raise ValueError(f"Inconsistent annotation for {stem}")
            rows.append(Pet(stem, label, {"1": "Cat", "2": "Dog"}[species_id]))
            seen.add(stem)
        return rows

    development = read_file("trainval.txt")
    test = read_file("test.txt")
    rng = random.Random(SEED)
    train, validation = [], []
    for label in range(NUM_CLASSES):
        group = sorted((p for p in development if p.label == label), key=lambda p: p.image_id)
        if len(group) < 2:
            raise ValueError(f"Missing training examples for class {label}")
        rng.shuffle(group)
        count = round(len(group) * 0.2)
        validation.extend(group[:count])
        train.extend(group[count:])
    return {"train": train, "validation": validation, "test": test}, [classes[i] for i in range(NUM_CLASSES)]


class PetDataset(Dataset):
    def __init__(self, image_dir, rows):
        self.image_dir = Path(image_dir)
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_dir / (row.image_id + ".jpg")) as image:
            return preprocess(image), row.label
