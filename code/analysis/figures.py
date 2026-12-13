"""Rebuild both report figures and the separate scratch diagnostic from the saved CSVs."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (201, 202, 203)
METHODS = {"scratch": ("Scratch", "#AE4021"), "frozen": ("Frozen", "#005987"),
           "finetune": ("Fine-tuned", "#13735B")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.axisbelow": True, "grid.color": "#dce2e7", "grid.linewidth": .5})


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def curves(results, report):
    fig, ax = plt.subplots(figsize=(3.5, 2.23))
    fig.subplots_adjust(left=.156, right=.965, bottom=.205, top=.855)
    epochs = range(1, 21)
    for method, (label, color) in METHODS.items():
        runs = [read(results / f"{method}_{s}_history.csv") for s in SEEDS]
        for run in runs:
            assert [int(row["epoch"]) for row in run] == list(epochs)
        for key, style in (("train_accuracy", "--"), ("val_accuracy", "-")):
            values = [100 * mean(float(r[key]) for r in rows) for rows in zip(*runs)]
            ax.plot(epochs, values, style, color=color, lw=1.15,
                    label=label if style == "-" else None)
    ax.set(xlim=(1, 20), ylim=(0, 103), xlabel="Epoch", xticks=[1, 5, 10, 15, 20],
           yticks=[0, 25, 50, 75, 100])
    ax.grid(axis="y")
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, .98), frameon=False,
              columnspacing=1, handlelength=1.5, handletextpad=.35, borderaxespad=.1)
    fig.savefig(report / "curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def breeds(results, report):
    rows = read(results / "breeds.csv")
    assert len(rows) == 37
    fig, ax = plt.subplots(figsize=(3.5, 2.70))
    fig.subplots_adjust(left=.161, right=.951, bottom=.20, top=.875)
    ax.plot([48, 100], [48, 100], "--", lw=.85, color="#626D77", zorder=1)
    for species, marker, colour in (("Cat", "o", "#AE4021"), ("Dog", "^", "#005987")):
        group = [r for r in rows if r["species"] == species]
        ax.scatter([float(r["finetune_mean"]) for r in group],
                   [float(r["frozen_mean"]) for r in group],
                   color=colour, s=21, marker=marker, label=species+" breeds",
                   edgecolor="white", linewidth=.4, zorder=3)
    short_names = {"American Pit Bull Terrier": "APBT", "Staffordshire Bull Terrier": "SBT"}
    labels = {"American Pit Bull Terrier": (35, 56), "Staffordshire Bull Terrier": (65, 58),
              "Birman": (86, 78), "Beagle": (37, 95)}
    for row in rows:
        if row["breed"] in labels:
            point = float(row["finetune_mean"]), float(row["frozen_mean"])
            ax.annotate(short_names.get(row["breed"], row["breed"]), xy=point, xytext=labels[row["breed"]],
                        fontsize=9, va="center", bbox=dict(fc="white", ec="none", pad=.2), arrowprops=dict(arrowstyle="-", lw=.55,
                        color="#505867", shrinkA=1, shrinkB=2.4))
    ax.set(xlim=(24, 103), ylim=(47, 103), xlabel="Fine-tuned accuracy (%)",
           ylabel="Frozen accuracy (%)", xticks=[30, 40, 50, 60, 70, 80, 90, 100],
           yticks=[50, 60, 70, 80, 90, 100])
    ax.grid(axis="y")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False,
              handletextpad=.15, borderaxespad=.1)
    fig.savefig(report / "breeds.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def scratch_detail(results):
    fig, panels = plt.subplots(1, 3, figsize=(10, 3.4))
    fig.subplots_adjust(left=.064, right=.978, bottom=.19, top=.75, wspace=.28)
    for seed, color in zip(SEEDS, ("#005987", "#AE4021", "#13735B")):
        rows = read(results / f"scratch_{seed}_history.csv")[-6:]
        for ax, (key, name, scale) in zip(panels, [("train_accuracy", "Training accuracy (%)", 100),
                                        ("val_accuracy", "Validation accuracy (%)", 100),
                                        ("val_loss", "Validation cross-entropy", 1)]):
            ax.plot([int(r["epoch"]) for r in rows], [scale * float(r[key]) for r in rows],
                    label=str(seed), marker="o", markersize=4.3, color=color, lw=1.65)
            ax.set_title(name, loc="left", fontsize=10)
            ax.set(xlabel="Epoch", xticks=range(15, 21))
            ax.grid(axis="y")
    fig.text(.064, .912, "ResNet-18 from scratch  /  Epochs 15–20", fontsize=14, weight="bold")
    panels[2].legend(loc="lower right", ncol=3, bbox_to_anchor=(1, 1.175), frameon=False)
    fig.savefig(ROOT / "analysis/scratch.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    results = parser.parse_args().results
    report = ROOT.parent / "Paper" / "report"
    if not report.is_dir():
        report = ROOT.parent / "report"
    figures = report / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    curves(results, figures)
    breeds(results, figures)
    scratch_detail(results)
