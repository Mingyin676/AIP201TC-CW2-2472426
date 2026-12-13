"""Calculate test scores from saved predictions, pairing images by identifier."""
from collections import Counter
import csv
from decimal import Decimal
import json
from math import comb
from pathlib import Path
import random
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (201, 202, 203)
METHODS = ("scratch", "frozen", "finetune")


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def accuracy(rows):
    return 100 * sum(r["truth"] == r["predicted"] for r in rows) / len(rows)


def read_predictions(output):
    expected = {r["image_id"]: (r["breed"], r["species"])
                for r in load_rows(output / "split.csv") if r["split"] == "test"}
    predictions = {}
    for method in METHODS:
        for seed in SEEDS:
            path = output / f"{method}_{seed}_test.csv"
            rows = load_rows(path)
            labels = {r["image_id"]: (r["truth"], r["species"]) for r in rows}
            if len(rows) != len(expected) or labels != expected:
                raise ValueError(f"Test manifest mismatch in {path.name}")
            predictions[method, seed] = sorted(rows, key=lambda r: r["image_id"])
    return predictions


def breed_scores(predictions):
    breeds = sorted({r["truth"] for r in predictions["scratch", 201]})
    for breed in breeds:
        result = {"breed": breed}
        for method in METHODS:
            for seed in SEEDS:
                rows = [r for r in predictions[method, seed] if r["truth"] == breed]
                result["species"] = rows[0]["species"]
                result["n_test"] = len(rows)
                result[f"{method}_{seed}"] = accuracy(rows)
            result[method + "_mean"] = mean(result[f"{method}_{s}"] for s in SEEDS)
        result["gain_points"] = result["frozen_mean"] - result["scratch_mean"]
        yield result


def paired_test(scratch, frozen):
    # Only pairs with exactly one correct label contribute to McNemar's test.
    counts = Counter((s["predicted"] == s["truth"], f["predicted"] == f["truth"])
                     for s, f in zip(scratch, frozen, strict=True))
    won = counts[False, True]
    lost = counts[True, False]
    n = won + lost
    tail = sum(comb(n, i) for i in range(min(won, lost) + 1))
    # Decimal preserves very small probabilities that would round to zero in float.
    p = min(Decimal(1), Decimal(2 * tail) / (2 ** n))
    return dict(seed=201, both_correct=counts[True, True], both_wrong=counts[False, False],
                frozen_only_correct=won, scratch_only_correct=lost, p_two_sided=f"{p:.8E}")


def analyse(output):
    predictions = read_predictions(output)
    scores = {}
    runs = {}
    summary = []
    for method in METHODS:
        scores[method] = [accuracy(predictions[method, s]) for s in SEEDS]
        print(method, "mean and sample SD", mean(scores[method]), stdev(scores[method]))
        row = dict(method=method, mean_accuracy=mean(scores[method]), sample_sd=stdev(scores[method]))
        for species in ("Cat", "Dog"):
            values = [accuracy([r for r in predictions[method, s] if r["species"] == species])
                      for s in SEEDS]
            row[species.lower()] = mean(values)
        for seed in SEEDS:
            name = f"{method}_{seed}"
            runs[name] = json.loads((output / (name + ".json")).read_text())
            row[f"test_{seed}"] = accuracy(predictions[method, seed])
            row[f"epoch_{seed}"] = runs[name]["best_epoch"]
        row["mean_seconds"] = mean(runs[f"{method}_{seed}"]["training_validation_seconds"] for seed in SEEDS)
        summary.append(row)
    write_rows(output / "test_summary.csv", summary)

    contrasts = []
    for left, right in (("frozen", "scratch"), ("finetune", "scratch"), ("finetune", "frozen")):
        differences = [a - b for a, b in zip(scores[left], scores[right], strict=True)]
        row = dict(comparison=f"{left} minus {right}", mean_points=mean(differences),
                   sample_sd=stdev(differences))
        row.update({f"seed_{seed}": value for seed, value in zip(SEEDS, differences)})
        contrasts.append(row)
    write_rows(output / "paired_differences.csv", contrasts)
    frozen = predictions["frozen", 201]
    test = paired_test(predictions["scratch", 201], frozen)
    print("Exact McNemar test", test)
    write_rows(output / "breeds.csv", list(breed_scores(predictions)))

    runs_by_image = zip(*(predictions["frozen", seed] for seed in SEEDS))
    missed = [group for group in runs_by_image if all(r["truth"] != r["predicted"] for r in group)]
    same_wrong = sum(len({r["predicted"] for r in group}) == 1 for group in missed)
    errors = [r for r in frozen if r["truth"] != r["predicted"]]
    sample = random.Random(201).sample(errors, min(20, len(errors)))
    selection = [dict(r, method="frozen", seed=201, failure_category="", visible_evidence="")
                 for r in sample]
    if selection:
        write_rows(output / "audit_selection.csv", selection)

    results = dict(runs=runs, scratch_accuracy=scores["scratch"], frozen_accuracy=scores["frozen"],
                   finetune_accuracy=scores["finetune"], paired_differences=contrasts, frozen_only_correct=test["frozen_only_correct"],
                   scratch_only_correct=test["scratch_only_correct"], mcnemar=test,
                   missed_by_all=len(missed), same_wrong_breed=same_wrong,
                   audit_sample_size=len(sample), species_counts=Counter(r["species"] for r in frozen))
    (output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    analyse(ROOT / "results")
