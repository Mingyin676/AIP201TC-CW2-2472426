"""Train three ResNet-18 variants and evaluate the best validation checkpoints."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import zipfile
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import PetDataset, SEED, locate, read_lists
from models import training_model, WEIGHT_FILE
from checks import check_files, check_models, environment, file_hash, head_hash
from analyse import SEEDS, METHODS, analyse
from audit import make_sheets
import crop_check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTS = ROOT / "initial_weights"
EXPECTED_SPLIT = "e9ea3b334e5e250551eaa626e58f0a523361681d573ed05e8ea624b8a6e69ea7"
BATCH = 64
EPOCHS = 20
LR = 0.001


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare_data(data_root):
    splits, classes = read_lists(data_root)
    images = locate(data_root, "images", splits["test"][0].image_id + ".jpg")
    records = [dict(split=part, image_id=p.image_id, class_index=p.label,
                    breed=classes[p.label], species=p.species)
               for part, rows in splits.items() for p in rows]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if digest != EXPECTED_SPLIT:
        raise ValueError("Unexpected data split. Use the original coursework annotation files.")
    counts = {part: Counter(p.label for p in rows) for part, rows in splits.items()}
    totals_by_class = [
        dict(breed=breed, **{part: totals[index] for part, totals in counts.items()})
        for index, breed in enumerate(classes)
    ]
    return {part: PetDataset(images, rows) for part, rows in splits.items()}, classes, records, totals_by_class


def epoch(model, loader, device, optimizer=None, frozen=False):
    training = optimizer is not None
    # Keep the running statistics of frozen BatchNorm layers fixed.
    model.train(training and not frozen)
    model.fc.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += labels.size(0)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
    return total_loss / count, correct / count


@torch.inference_mode()
def predict(model, loader, device, classes):
    model.eval()
    records = []
    for images, labels in loader:
        probs, indices = model(images.to(device)).softmax(1).max(1)
        for target, predicted, prob in zip(labels.tolist(), indices.tolist(), probs.tolist()):
            row = loader.dataset.rows[len(records)]
            records.append(dict(image_id=row.image_id, species=row.species, truth=classes[target],
                                predicted=classes[predicted], confidence=prob))
    return records


def run(method, seed, datasets, classes, output, checkpoints, workers, info):
    name = f"{method}_{seed}"
    checkpoint = checkpoints / (name + ".pt")
    prediction_file = output / (name + "_test.csv")
    history_file = output / (name + "_history.csv")
    completion = output / (name + ".json")
    config = dict(method=method, seed=seed, split_seed=SEED, split_sha256=EXPECTED_SPLIT,
                  epochs=EPOCHS, batch_size=BATCH, learning_rate=LR, optimizer="Adam",
                  workers=workers, **info)
    files = {"checkpoint": checkpoint, "predictions": prediction_file, "history": history_file}
    if completion.exists():
        saved = json.loads(completion.read_text())
        if saved["config"] != config:
            raise ValueError(f"Settings changed since {name}. Use the same command or a fresh copy.")
        for key, path in files.items():
            if file_hash(path) != saved[key + "_sha256"]:
                raise ValueError(f"Changed file: {path}. Preserve this folder and use a fresh copy.")
        print(f"Using completed fit: {name}", flush=True)
        return
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    options = dict(batch_size=BATCH, num_workers=workers, pin_memory=True,
                   persistent_workers=bool(workers))
    train_loader = DataLoader(datasets["train"], shuffle=True,
                              generator=torch.Generator().manual_seed(seed), **options)
    val_loader = DataLoader(datasets["validation"], **options)
    model = training_model(method, len(classes), WEIGHTS)
    initial_head = head_hash(model)
    if method == "frozen":
        backbone = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("fc.")}
    model.to("cuda")
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=LR)
    history = []
    best = -1.0
    best_epoch = 0
    start = time.perf_counter()
    for number in range(1, EPOCHS + 1):
        loss, acc = epoch(model, train_loader, "cuda", optimizer, method == "frozen")
        val_loss, val_acc = epoch(model, val_loader, "cuda")
        history.append(dict(epoch=number, train_loss=loss, train_accuracy=acc,
                            val_loss=val_loss, val_accuracy=val_acc))
        if val_acc > best:
            best, best_epoch = val_acc, number
            state = dict(state_dict=model.state_dict(), classes=classes, method=method,
                         seed=seed, epoch=number, preprocess="rgb-short256-center224-imagenet-v1")
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(checkpoint)
        write_csv(history_file, history)
        print(f"{name}  epoch {number:2}/{EPOCHS}  train loss {loss:.3f}  acc {acc:.2%}  "
              f"val loss {val_loss:.3f}  acc {val_acc:.2%}", flush=True)
    seconds = time.perf_counter() - start
    del train_loader, val_loader
    if method == "frozen":
        trained = model.state_dict()
        if any(not torch.equal(v, trained[k].cpu()) for k, v in backbone.items()):
            raise RuntimeError("The frozen backbone or its BatchNorm statistics changed.")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state["state_dict"])
    test_loader = DataLoader(datasets["test"], batch_size=BATCH, num_workers=workers)
    predictions = predict(model, test_loader, "cuda", classes)
    write_csv(prediction_file, predictions)
    test_accuracy = sum(row["truth"] == row["predicted"] for row in predictions) / len(predictions)
    print(f"{name}  selected epoch {best_epoch}  best val {best:.2%}  test {test_accuracy:.2%}", flush=True)
    summary = dict(config=config, best_epoch=best_epoch, best_val_accuracy=best,
                   training_validation_seconds=seconds,
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   initial_head_sha256=initial_head, test_accuracy=test_accuracy)
    for key, path in files.items():
        summary[key + "_sha256"] = file_hash(path)
    write_json(completion, summary)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_crops(data_root, datasets, classes, checkpoints, output):
    print("Comparing centre and head crops on the validation set...", flush=True)
    models = crop_check.load_models(classes, "cuda", checkpoints, output, SEEDS)
    samples = crop_check.validation_rows(data_root, datasets["validation"].rows, classes, output)
    rows = crop_check.evaluate(samples, models, classes, "cuda")
    if len(rows) != 735:
        raise ValueError(f"Expected 735 paired validation images, found {len(rows)}.")
    write_csv(output / "crop_check.csv", rows)
    write_csv(output / "crop_counts.csv", crop_check.summarise(rows, SEEDS))


def pack(archive, output, checkpoints):
    sources = [*HERE.glob("*.py"), ROOT / "README.md"]
    paths = [*sources, *output.glob("*.csv"), *output.glob("*.json"),
             *output.glob("audit_views_*.jpg"), *checkpoints.glob("*.pt")]
    tmp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        for path in paths:
            bundle.write(path, path.relative_to(ROOT))
    with zipfile.ZipFile(tmp) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Archive verification failed. Check free disk space and retry.")
    tmp.rename(archive)
    print(f"Done. Return {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "oxford_IIIT_pet")
    parser.add_argument("--workers", type=int, default=2, choices=(0, 2))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    archive = ROOT / "lab_results.zip"
    if archive.exists() and not args.check_only:
        parser.error("lab_results.zip already exists. Keep it and use a new folder for a new study.")
    info = environment(ROOT)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f"Checking the split, images and validation boxes in {args.data_root}...", flush=True)
    datasets, classes, records, counts = prepare_data(args.data_root)
    info["data_sha256"] = check_files(args.data_root, datasets)
    if info["data_sha256"] != "50a8c327ccb0e1a29f5e779b3ed8c8589e34d9f8f5820f81d3ab1e26de5d71da":
        parser.error("Image or XML contents differ. Use the supplied Oxford-IIIT Pet archive.")
    check_models(METHODS, SEEDS, WEIGHTS, classes)
    info["weights_sha256"] = file_hash(WEIGHTS / WEIGHT_FILE)
    info["code_sha256"] = {p.name: file_hash(p) for p in HERE.glob("*.py")}
    print("Checks passed. Train 2944 | validation 736 | test 3669 | paired crops 735.", flush=True)
    if args.check_only:
        return

    output, checkpoints = ROOT / "results", ROOT / "checkpoints"
    for folder in (output, checkpoints):
        folder.mkdir(exist_ok=True)
    protocol = output / "protocol.json"
    settings = dict(info, workers=args.workers, methods=list(METHODS), seeds=list(SEEDS),
                    split_sha256=EXPECTED_SPLIT, epochs=EPOCHS, batch_size=BATCH, learning_rate=LR)
    if protocol.exists() and json.loads(protocol.read_text()) != settings:
        parser.error("Run settings changed. Restore the previous settings or use a fresh folder.")
    if not protocol.exists():
        write_json(protocol, settings)
    write_csv(output / "split.csv", records)
    write_csv(output / "class_counts.csv", counts)
    for i, seed in enumerate(SEEDS):
        # Rotate the order so that each strategy runs first once.
        for method in METHODS[i:] + METHODS[:i]:
            print(f"Starting {method}, seed {seed}", flush=True)
            run(method, seed, datasets, classes, output, checkpoints, args.workers, info)
    analyse(output)
    if (output / "audit_selection.csv").is_file():
        make_sheets(output, datasets["test"].image_dir)
    run_crops(args.data_root, datasets, classes, checkpoints, output)
    pack(archive, output, checkpoints)


if __name__ == "__main__":
    main()
