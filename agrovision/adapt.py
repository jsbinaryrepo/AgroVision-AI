"""Adapt MobileNetV3 using field-like images and an explicit unsupported class."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train import LABELS, SEED, SIZE, Leaves, build, collect, fit_temperature, metrics

UNKNOWN = len(LABELS)


def reserve(rows):
    """Reserve 20% development and 20% test examples within each label."""
    rng = random.Random(SEED + 1)
    by_label = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    splits = {name: [] for name in ("train", "val", "test")}
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda r: r["sha256"])
        if len({r["group"] for r in group}) != len(group):
            raise ValueError("Expected one deduplicated image per external group")
        rng.shuffle(group)
        n = max(1, round(len(group) * 0.2))
        for split, examples in zip(splits, (group[2*n:], group[:n], group[n:2*n])):
            splits[split].extend(examples)
    return splits


def policy(logits, labels, quality, temperature, threshold, blur_floor):
    scores, predictions = (logits / temperature).softmax(1).max(1)
    accepted = (predictions < UNKNOWN) & (scores >= threshold) & (quality >= blur_floor)
    correct = int(((predictions == labels) & accepted).sum())
    count = int(accepted.sum())
    return dict(total=len(labels), accepted=count, coverage=count / len(labels),
                correct_accepted=correct, accepted_error_rate=(count - correct) / count if count else None)


def report(net, sets, device, temperature, threshold, blur_floor):
    result = {}
    for name, loader in sets.items():
        logits, labels, quality = collect(net, loader, device)
        row = dict(selective=policy(logits, labels, quality, temperature, threshold, blur_floor))
        if name != "unknown_test":
            row.update(metrics(logits, labels))
            for index, counts in enumerate(row["confusion"]):
                counts.append(int((labels == index).sum()) - sum(counts))
        result[name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with (args.data / "manifest.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    data = {s: [r for r in rows if r["split"] == s]
            for s in ("train", "val", "test", "external", "unknown")}
    field = reserve(data["external"])
    unknown = reserve(data["unknown"])

    def loader(items, augment=False):
        return DataLoader(Leaves(items, args.data, augment), batch_size=32, shuffle=augment)

    net = build("mobilenet", args.weights, classes=UNKNOWN + 1).to(device)
    net.features.requires_grad_(False)
    encoder = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
    print("Extracting training and validation features", flush=True)
    training = data["train"] + field["train"] + unknown["train"]
    features, labels, _ = collect(encoder, loader(training, augment=True), device)
    labels[labels < 0] = UNKNOWN
    field_features = collect(encoder, loader(field["val"]), device)
    lab_features = collect(encoder, loader(data["val"]), device)
    unknown_features = collect(encoder, loader(unknown["val"]), device)
    cached = DataLoader(TensorDataset(features, labels), batch_size=32, shuffle=True)

    counts = Counter(r["label"] for r in training)
    class_weight = torch.tensor([len(training) / counts[label] for label in [*LABELS, "unknown"]],
                                dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optim = torch.optim.AdamW(net.classifier.parameters(), lr=0.0007, weight_decay=0.001)
    history, best, stale = [], -1, 0
    for epoch in range(25):
        net.classifier.train()
        for batch, target in cached:
            optim.zero_grad()
            criterion(net.classifier(batch.to(device)), target.to(device)).backward()
            optim.step()
        net.classifier.eval()
        with torch.no_grad():
            field_score = metrics(net.classifier(field_features[0].to(device)).cpu(),
                                  field_features[1])["macro_f1"]
            lab_score = metrics(net.classifier(lab_features[0].to(device)).cpu(),
                                lab_features[1])["macro_f1"]
        score = 0.75 * field_score + 0.25 * lab_score
        history.append(dict(epoch=epoch + 1, pv_macro_f1=lab_score, pd_macro_f1=field_score))
        print(history[-1], flush=True)
        if score > best:
            best, stale = score, 0
            state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        else:
            stale += 1
            if stale == 5:
                break

    net.load_state_dict(state)
    with torch.no_grad():
        field_logits = net.classifier(field_features[0].to(device)).cpu()
        unknown_logits = net.classifier(unknown_features[0].to(device)).cpu()
    targets = torch.full_like(unknown_features[1], UNKNOWN)
    temperature = fit_temperature(torch.cat([field_logits, unknown_logits]),
                                  torch.cat([field_features[1], targets]))
    blur_floor = float(np.quantile(torch.cat([field_features[2], lab_features[2]]), 0.01))
    candidates = []
    for threshold in np.linspace(0.3, 0.99, 70):
        novel = policy(unknown_logits, unknown_features[1], unknown_features[2],
                       temperature, threshold, blur_floor)
        known = policy(field_logits, field_features[1], field_features[2],
                       temperature, threshold, blur_floor)
        if novel["coverage"] <= 0.10 and known["accepted"]:
            candidates.append((known["correct_accepted"], -(known["accepted"] - known["correct_accepted"]),
                               float(threshold)))
    threshold = max(candidates)[2] if candidates else 1.01

    tests = {"plantdoc": loader(field["test"]), "plantvillage": loader(data["test"]),
             "unknown_test": loader(unknown["test"])}
    candidate = report(net, tests, device, temperature, threshold, blur_floor)

    prior = torch.load(args.reference, map_location="cpu", weights_only=True)
    prior_net = build(prior["name"]).to(device)
    prior_net.load_state_dict(prior["state"])
    reference = report(prior_net, tests, device, prior["temperature"],
                       prior["threshold"], prior["blur_floor"])
    summary = dict(candidate=candidate, reference=reference, history=history,
                   confusion_rows=LABELS, confusion_columns=[*LABELS, "unknown"],
                   settings=dict(temperature=temperature, threshold=threshold, blur_floor=blur_floor),
                   field_split={s: len(x) for s, x in field.items()},
                   unknown_split={s: len(x) for s, x in unknown.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "adaptation-metrics.json").write_text(json.dumps(summary, indent=2))
    torch.save(dict(name="mobilenet", state=state, labels=LABELS, size=SIZE,
                    temperature=temperature, threshold=threshold, blur_floor=blur_floor,
                    unknown_class=UNKNOWN), args.output / "adapted.pt")
    for name, run in [("candidate", candidate), ("reference", reference)]:
        concise = {k: {x: y for x, y in v.items() if x in ("accuracy", "macro_f1", "selective")}
                   for k, v in run.items()}
        print(name, json.dumps(concise), flush=True)


if __name__ == "__main__":
    main()
