"""Plot learning curves and summarize the measured comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads((args.output / "metrics.json").read_text())
    audit = json.loads((args.output / "audit.json").read_text())
    selected = report["selected"]
    fig, panels = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, run in report["models"].items():
        history = run["history"]
        epochs = [row["epoch"] for row in history]
        for key, linestyle in [("train_loss", "-"), ("val_loss", "--")]:
            panels[0].plot(epochs, [row[key] for row in history], linestyle,
                           label=f"{name} {key.replace('_', ' ')}")
        panels[1].plot(epochs, [row["val_macro_f1"] for row in history], label=name)
    for panel, title in zip(panels, ["Cross-entropy loss", "Validation macro F1"]):
        panel.set(xlabel="Epoch", title=title)
        panel.legend()
        panel.grid(alpha=0.25)
    fig.savefig(args.output / "learning-curves.png", dpi=150)
    plt.close(fig)

    labels = ["Maize rust", "Maize blight", "Maize healthy",
              "Tomato early blight", "Tomato late blight", "Tomato healthy"]
    fig, panels = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for panel, split, title in zip(panels, ("test", "external"), ("PlantVillage", "PlantDoc")):
        matrix = report["models"][selected][split]["confusion"]
        panel.imshow(matrix, cmap="Greens")
        panel.set(title=title, xlabel="Predicted", ylabel="Actual",
                  xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels)
        panel.set_xticklabels(labels, rotation=45, ha="right")
        for y, row in enumerate(matrix):
            for x, count in enumerate(row):
                panel.text(x, y, count, ha="center", va="center",
                           color="white" if count > 0.55 * max(map(max, matrix)) else "black")
    fig.savefig(args.output / "confusion-matrices.png", dpi=150)
    plt.close(fig)

    lines = [
        "# AgroVision AI evaluation",
        "",
        f"**Selected checkpoint:** `{selected}.pt`, chosen by validation macro F1. "
        f"Training and inference benchmarking used {report['device'].upper()} and {report['size']} px inputs.",
        "",
        "| Model | Validation macro F1 | PlantVillage test accuracy | PlantVillage test macro F1 | PlantDoc accuracy | PlantDoc macro F1 | Median forward pass | Checkpoint |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, run in report["models"].items():
        test, external = run["test"], run["external"]
        lines.append(f"| {name} | {run['val_macro_f1']:.3f} | {percent(test['accuracy'])} | "
                     f"{test['macro_f1']:.3f} | {percent(external['accuracy'])} | "
                     f"{external['macro_f1']:.3f} | {run['inference_ms_p50']:.1f} ms | "
                     f"{run['checkpoint_bytes'] / 1e6:.2f} MB |")
    lines.extend(["", "PlantDoc macro scores average the five mapped classes with test support. "
                  "PlantVillage macro scores average six. Both models use a six-way classifier.",
                  "", "## Audit", "",
                  "| Crop and condition | Train | Validation | PlantVillage test | PlantDoc |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for label in report["labels"]:
        display = label.replace("___", " / ").replace("_", " ").strip()
        counts = [audit["counts"][s][label] for s in ("train", "val", "test", "external")]
        lines.append(f"| {display} | " + " | ".join(map(str, counts)) + " |")
    lines.extend([
        "",
        f"The audit matched {audit['leaf_metadata_matches']} PlantVillage images to published leaf IDs "
        f"and flagged {audit['near_duplicate_candidate_pairs']} low-distance perceptual hash pairs. "
        f"It removed {audit['exact_duplicates_removed']} exact decoded duplicates, "
        f"{audit['external_near_repeats_removed']} within-PlantDoc repeats, "
        f"{audit['external_overlap_removed']} PlantDoc sample(s) grouped with PlantVillage, and "
        f"{audit['conflicting_cluster_images_removed']} examples from ambiguous duplicate clusters. "
        f"{audit['corrupt']} source images failed decoding. Leaf IDs cover only part of the sample. "
        "Perceptual hashes can miss heavily cropped or transformed copies.",
        "",
        "A sample review showed plain backgrounds in PlantVillage and variable framing, "
        "background foliage, and watermarks in PlantDoc. PlantVillage images were 256 × 256. "
        "The PlantDoc images ranged from 150 to 4,608 pixels wide and from 150 to 5,312 pixels high.",
        "",
        "## Selected model by class",
        "",
        "| PlantDoc class | Support | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    model = report["models"][selected]
    for label in report["labels"]:
        row = model["external"]["per_class"].get(label)
        if row:
            lines.append(f"| {label.replace('___', ' / ').replace('_', ' ').strip()} | "
                         f"{int(row['support'])} | {row['precision']:.3f} | "
                         f"{row['recall']:.3f} | {row['f1-score']:.3f} |")
    display = lambda label: label.replace("___", " / ").replace("_", " ").strip()
    matrix = model["external"]["confusion"]
    confusions = sorted(((count, y, x) for y, row in enumerate(matrix)
                         for x, count in enumerate(row) if x != y and count), reverse=True)[:3]
    lines.extend(["", "The most frequent PlantDoc errors were:"])
    for count, y, x in confusions:
        lines.append(f"- {display(report['labels'][y])} → {display(report['labels'][x])} ({count})")
    lines.extend(["", "## Abstention", "",
                  "| Evaluation set | Accepted | Total | Coverage | Error among accepted |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, score in [("PlantVillage", model["test"]["selective"]),
                        ("PlantDoc", model["external"]["selective"]),
                        ("PlantDoc with simulated blur", model["stress"]["blur"]),
                        ("PlantDoc with simulated dim lighting", model["stress"]["dim"])]:
        lines.append(f"| {name} | {score['accepted']} | {score['total']} | "
                     f"{percent(score['coverage'])} | {percent(score['accepted_error_rate'])} |")
    unknown = model["unknown"]
    lines.extend([
        "",
        f"The model accepted **{unknown['false_accepts']} of {unknown['total']}** "
        "unsupported PlantDoc apple, grape, and soybean images. "
        "This stress test measures false acceptance on three unsupported crops with the same fixed thresholds.",
        "",
        "The validation set was also used to fit temperature and choose confidence and sharpness "
        "thresholds. Grad-CAM indicates image regions that influenced the score. Severity requires "
        "separate lesion and leaf labels. Independently collected photos, multi-leaf images, and "
        "non-leaf inputs were outside this experiment.",
        "",
        "The JSON report contains per-class support, precision, recall, F1, and confusion matrices "
        "for both models. Confusion matrix rows are true labels and columns are predictions, both "
        "in the JSON label order.",
    ])
    (args.output / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
