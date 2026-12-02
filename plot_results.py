"""Render figures from measured HAR results, never from hard-coded metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def main(folder):
    results = pd.read_csv(folder / "results.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    names = results.method.str.replace("Logistic Regression", "Logistic\nRegression").str.replace(" + ", " +\n", regex=False).str.replace("Raw SVM", "Raw\nSVM")
    x = np.arange(len(results))
    fig, axes = plt.subplots(1, 3, figsize=(max(13, len(results) * 3), 4.8))
    for offset, metric, color in [(-0.19, "accuracy", "#3569a8"), (0.19, "macro_f1", "#df9143")]:
        bars = axes[0].bar(x + offset, results[metric], width=.38, label=metric.replace("_", " "), color=color)
        if metric == "macro_f1":
            axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axes[0].set(ylim=(0, 1.12), title="Official test performance", ylabel="Score")
    axes[0].legend(loc="lower left")
    bars = axes[1].bar(x, results.channels, color="#518c75")
    axes[1].bar_label(bars, padding=3)
    axes[1].set(ylim=(0, 10.5), title="Channels after final refit", ylabel="Channels (out of 9)")
    bars = axes[2].bar(x, results.runtime_seconds, color="#9275b3")
    axes[2].bar_label(bars, fmt="%.2f", padding=3)
    axes[2].set(title="Final pipeline runtime", ylabel="Wall time (seconds)")
    axes[2].margins(y=.2)
    for ax in axes:
        ax.set_xticks(x, names)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("UCI HAR: upstairs vs downstairs | subject-disjoint evaluation", fontsize=13)
    fig.text(.5, .01, "Runtime: refit preprocessing (FPCA where applicable), transform test, fit model/selector, predict. Search excluded.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .95))
    fig.savefig(folder / "method_comparison.png", dpi=180)
    plt.close(fig)

    selection = pd.read_csv(folder / "selected_channels.csv")
    channels = selection.channel.unique()
    methods = ["FSFC", "FSFC + SVM"]
    best = json.loads((folder / "best_validation.json").read_text())
    rows = []
    for method in methods:
        rows.append([ch in best[method]["selected_channels"] for ch in channels])
        final = selection[selection.method == method].set_index("channel")
        rows.append([bool(final.loc[ch, "selected"]) for ch in channels])
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.imshow(np.array(rows, dtype=int), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(9), channels, rotation=35, ha="right")
    ax.set_yticks(range(4), ["FSFC: validation fit", "FSFC: final refit",
                           "FSFC + SVM: validation fit", "FSFC + SVM: final refit"])
    for i, row in enumerate(rows):
        for j, active in enumerate(row):
            ax.text(j, i, "1" if active else "0", ha="center", va="center", color="white" if active else "#333333")
    ax.set_title("FSFC channel selection (1 = selected, 0 = excluded)\nEach pipeline selects its own settings by validation macro-F1")
    fig.tight_layout()
    fig.savefig(folder / "channel_selection.png", dpi=180)
    plt.close(fig)

    predictions = pd.read_csv(folder / "test_predictions.csv")
    nrows = (len(results) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(9, 4 * nrows), squeeze=False)
    for ax, method in zip(axes.flat, results.method):
        frame = predictions[predictions.method == method]
        cm = confusion_matrix(frame.label, frame.prediction, labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Downstairs", "Upstairs"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(method)
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    fig.suptitle("Official test confusion matrices (891 windows)")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrices.png", dpi=180)
    plt.close(fig)
    print("Saved method_comparison.png, channel_selection.png, confusion_matrices.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/har/formal"))
    main(parser.parse_args().results)
