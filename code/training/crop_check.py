"""Re-evaluate the new frozen checkpoints on two validation views."""
import csv
import hashlib
import json
import xml.etree.ElementTree as ET

from PIL import Image
import torch

from data import locate, normalize, resize_image
from models import ResNet18


def load_models(classes, device, checkpoints, output, seeds):
    models = {}
    for seed in seeds:
        path = checkpoints / f"frozen_{seed}.pt"
        record = json.loads((output / f"frozen_{seed}.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {path.name}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["classes"] != classes or saved["epoch"] != record["best_epoch"]
                or saved["seed"] != seed or saved["method"] != "frozen"
                or saved["preprocess"] != "rgb-short256-center224-imagenet-v1"):
            raise ValueError(f"Checkpoint metadata mismatch for {path.name}")
        model = ResNet18(len(classes))
        model.load_state_dict(saved["state_dict"])
        models[seed] = model.eval().to(device)
    return models


def views(image, box):
    resized = resize_image(image)
    centre = [round((side - 224) / 2) for side in resized.size]
    shifted = []
    retained = 1.0
    for axis, size, original, start in zip("xy", resized.size, image.size, centre):
        # Convert the inclusive VOC box to pixel edges on the resized image.
        low = (int(box.findtext(axis + "min")) - 1) * size / original
        high = int(box.findtext(axis + "max")) * size / original
        overlap = max(0, min(high, start + 224) - max(low, start))
        retained *= overlap / (high - low)
        offset = round((low + high - 224) / 2)
        shifted.append(max(0, min(size - 224, offset)))

    def crop(offset):
        x, y = offset
        return normalize(resized.crop((x, y, x + 224, y + 224)))

    return crop(centre), crop(shifted), retained


def validation_rows(root, items, classes, output):
    with (output / "split.csv").open(newline="") as stream:
        expected = [(r["image_id"], r["breed"]) for r in csv.DictReader(stream)
                    if r["split"] == "validation"]
    if [(r.image_id, classes[r.label]) for r in items] != expected:
        raise ValueError("Validation split differs from the laboratory split.")
    images = locate(root, "images", items[0].image_id + ".jpg")
    boxes = locate(root, "annotations", "trainval.txt") / "xmls"
    for item in items:
        xml = boxes / (item.image_id + ".xml")
        if item.image_id == "Egyptian_Mau_14":
            continue
        box = ET.parse(xml).find("object/bndbox")
        with Image.open(images / (item.image_id + ".jpg")) as image:
            centre, head, fraction = views(image, box)
        row = dict(image_id=item.image_id, truth=classes[item.label],
                   box_group="inside" if fraction == 1 else "clipped",
                   fraction_retained=fraction)
        yield row, centre, head


@torch.inference_mode()
def evaluate(samples, models, classes, device):
    rows = []
    batch = []
    for sample in samples:
        batch.append(sample)
        if len(batch) == 32:
            rows.extend(predict_batch(batch, models, classes, device))
            batch.clear()
    if batch:
        rows.extend(predict_batch(batch, models, classes, device))
    return rows


def predict_batch(batch, models, classes, device):
    rows, centres, heads = zip(*batch)
    inputs = torch.stack(centres + heads).to(device)
    for seed, model in models.items():
        centre, head = model(inputs).argmax(1).chunk(2)
        for row, before, after in zip(rows, centre.tolist(), head.tolist()):
            row[f"center_{seed}"] = classes[before]
            row[f"head_{seed}"] = classes[after]
    return rows


def summarise(rows, seeds):
    summary = []
    for group in ("inside", "clipped", "all"):
        subset = [r for r in rows if group == "all" or r["box_group"] == group]
        for seed in seeds:
            before = [r[f"center_{seed}"] == r["truth"] for r in subset]
            after = [r[f"head_{seed}"] == r["truth"] for r in subset]
            summary.append(dict(group=group, seed=seed, images=len(subset),
                                center_correct=sum(before), head_correct=sum(after),
                                corrected=sum(b and not a for a, b in zip(before, after)),
                                lost=sum(a and not b for a, b in zip(before, after))))
    return summary
