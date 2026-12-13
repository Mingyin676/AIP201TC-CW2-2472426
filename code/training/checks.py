"""Verify the lab environment, input data and paired model initialisation."""
import hashlib
import platform
import shutil
import xml.etree.ElementTree as ET

import torch
import numpy
import PIL

from data import locate
from models import training_model


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment(root):
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device. Activate AIP201 on the laboratory RTX 3090.")
    info = dict(python=platform.python_version(), torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                pillow=PIL.__version__, numpy=numpy.__version__,
                cudnn=torch.backends.cudnn.version())
    print(info, flush=True)
    if (not info["python"].startswith("3.11.") or info["torch"] != "2.5.1+cu121"
            or info["gpu"].removeprefix("NVIDIA GeForce ") != "RTX 3090"):
        raise RuntimeError("Expected Python 3.11, PyTorch 2.5.1+cu121 and an RTX 3090.")
    if shutil.disk_usage(root).free < 1200 * 1024**2:
        raise RuntimeError("Free at least 1.2 GiB on the drive holding FullLab.")
    return info


def check_files(root, datasets):
    images = datasets["train"].image_dir
    boxes = locate(root, "annotations", "trainval.txt") / "xmls"
    digest = hashlib.sha256()
    for split, dataset in datasets.items():
        for pet in dataset.rows:
            image = images / (pet.image_id + ".jpg")
            digest.update(image.read_bytes())
            if split != "validation" or pet.image_id == "Egyptian_Mau_14":
                continue
            xml = boxes / (pet.image_id + ".xml")
            content = xml.read_bytes()
            if ET.fromstring(content).find("object/bndbox") is None:
                raise ValueError(f"Missing bounding box: {xml}")
            digest.update(content)
    return digest.hexdigest()


def check_models(methods, seeds, weights_dir, classes):
    for seed in seeds:
        heads = set()
        for method in methods:
            torch.manual_seed(seed)
            model = training_model(method, len(classes), weights_dir)
            heads.add(head_hash(model))
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if count != (18981 if method == "frozen" else 11195493):
                raise ValueError(f"Unexpected trainable parameter count for {method}: {count}")
        if len(heads) != 1:
            raise ValueError(f"Unmatched classifier for seed {seed}")


def head_hash(model):
    tensors = [p.detach().cpu().numpy().tobytes() for p in model.fc.parameters()]
    return hashlib.sha256(b"".join(tensors)).hexdigest()
