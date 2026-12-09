"""Train and compare a small CNN and MobileNetV3 on the audited manifest."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms

from prepare import LABELS, SEED

SIZE = 128
LABELS = list(LABELS)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NORMALIZE = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def canvas(image):
    return ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BILINEAR,
                        color=(124, 116, 104))


def quality(image):
    gray = np.asarray(canvas(image).convert("L"), dtype=np.float32)
    center = gray[1:-1, 1:-1]
    laplacian = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
                 + gray[1:-1, 2:] - 4 * center)
    return float(laplacian.var())


class Leaves(Dataset):
    def __init__(self, rows, root, augment=False, stress=None):
        self.rows, self.root, self.augment, self.stress = rows, root, augment, stress
        self.jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_image(self.root / row["path"])
        if self.stress == "blur":
            image = image.filter(ImageFilter.GaussianBlur(max(2, min(image.size) / 40)))
        if self.stress == "dim":
            image = ImageEnhance.Brightness(image).enhance(0.45)
        sharpness = quality(image)
        image = canvas(image)
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            image = self.jitter(image)
        return NORMALIZE(image), LABELS.index(row["label"]) if row["label"] != "unknown" else -1, sharpness


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, outputs in [(3, 16), (16, 32), (32, 64)]:
            layers.extend([nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                           nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, len(LABELS))

    def forward(self, images):
        return self.classifier(self.avgpool(self.features(images)).flatten(1))


def build(name, weights=None, classes=len(LABELS)):
    if name == "baseline":
        return Baseline()
    model = models.mobilenet_v3_small(weights=None)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model


@torch.no_grad()
def collect(network, loader, device):
    network.eval()
    predictions, truth, sharpness = [], [], []
    for images, labels, scores in loader:
        predictions.append(network(images.to(device)).cpu())
        truth.append(labels)
        sharpness.append(scores)
    return torch.cat(predictions), torch.cat(truth), torch.cat(sharpness)


def metrics(logits, truth):
    prediction = logits.argmax(1)
    # Macro scores use classes represented in this evaluation set.
    supported = sorted(truth.unique().tolist())
    report = classification_report(truth, prediction, labels=supported, zero_division=0,
                                   target_names=[LABELS[i] for i in supported], output_dict=True)
    return dict(accuracy=accuracy_score(truth, prediction), macro_f1=report["macro avg"]["f1-score"],
                per_class=report, confusion=confusion_matrix(truth, prediction,
                                                              labels=list(range(len(LABELS)))).tolist())


def coverage_metrics(logits, truth, sharpness, temperature, threshold, blur_floor):
    confidence, prediction = (logits / temperature).softmax(1).max(1)
    accept = (confidence >= threshold) & (sharpness >= blur_floor)
    count = int(accept.sum())
    errors = int(((prediction != truth) & accept).sum())
    return dict(total=len(truth), accepted=count, coverage=count / len(truth),
                accepted_errors=errors, accepted_error_rate=errors / count if count else None)


def fit_temperature(logits, truth):
    candidates = torch.logspace(-1, 1, 81)
    return float(min(candidates, key=lambda t: nn.functional.cross_entropy(logits / t, truth)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--baseline-epochs", type=int, default=7)
    parser.add_argument("--mobile-epochs", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with (args.data / "manifest.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_split = {s: [r for r in rows if r["split"] == s]
                for s in ("train", "val", "test", "external", "unknown")}

    def loader(split, augment=False, stress=None):
        return DataLoader(Leaves(by_split[split], args.data, augment, stress),
                          batch_size=32, shuffle=augment)

    criterion = nn.CrossEntropyLoss()
    results = {}
    for name, epochs in [("baseline", args.baseline_epochs), ("mobilenet", args.mobile_epochs)]:
        net = build(name, args.weights if name == "mobilenet" else None).to(device)
        if name == "mobilenet":
            net.features.requires_grad_(False)
            encoder = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
            features, labels, scores = collect(encoder, loader("train", augment=True), device)
            training = DataLoader(TensorDataset(features, labels, scores), batch_size=32, shuffle=True)
            learner = net.classifier
        else:
            training, learner = loader("train", augment=True), net
        optim = torch.optim.AdamW(learner.parameters(), lr=0.001, weight_decay=0.0001)
        best, stale, history = -1, 0, []
        for epoch in range(epochs):
            learner.train()
            loss_sum = count = 0
            for inputs, labels, _ in training:
                inputs, labels = inputs.to(device), labels.to(device)
                optim.zero_grad()
                loss = criterion(learner(inputs), labels)
                loss.backward()
                optim.step()
                loss_sum += loss.item() * len(labels)
                count += len(labels)
            logits, truth, _ = collect(net, loader("val"), device)
            score = metrics(logits, truth)["macro_f1"]
            history.append(dict(epoch=epoch + 1, train_loss=loss_sum / count,
                                val_loss=criterion(logits, truth).item(), val_macro_f1=score))
            print(name, history[-1], flush=True)
            if score > best:
                best, stale = score, 0
                state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
            else:
                stale += 1
                if stale == 4:
                    break
        results[name] = dict(val_macro_f1=best, history=history, state=state)

    winner = max(results, key=lambda name: results[name]["val_macro_f1"])
    for name, result in results.items():
        net = build(name).to(device)
        net.load_state_dict(result.pop("state"))
        val_logits, val_truth, val_quality = collect(net, loader("val"), device)
        temperature = fit_temperature(val_logits, val_truth)
        blur_floor = float(np.quantile(val_quality, 0.01))
        threshold = 1.01
        for candidate in np.linspace(0.35, 0.99, 33):
            policy = coverage_metrics(val_logits, val_truth, val_quality, temperature,
                                      candidate, blur_floor)
            if policy["accepted"] >= 20 and policy["accepted_error_rate"] <= 0.1:
                threshold = float(candidate)
                break
        result.update(temperature=temperature, threshold=threshold, blur_floor=blur_floor)
        for split in ("val", "test", "external"):
            values = collect(net, loader(split), device)
            result[split] = metrics(*values[:2])
            result[split]["selective"] = coverage_metrics(*values, temperature, threshold, blur_floor)
        result["stress"] = {stress: coverage_metrics(*collect(net, loader("external", stress=stress), device),
                                                    temperature, threshold, blur_floor)
                            for stress in ("blur", "dim")}
        unknown = coverage_metrics(*collect(net, loader("unknown"), device),
                                   temperature, threshold, blur_floor)
        result["unknown"] = dict(total=unknown["total"], false_accepts=unknown["accepted"],
                                 false_accept_rate=unknown["coverage"])
        sample = next(iter(loader("val")))[0][:1].to(device)
        with torch.no_grad():
            net(sample)
            times = []
            for _ in range(20):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                net(sample)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)
        result["inference_ms_p50"] = float(np.median(times))
        checkpoint = args.output / f"{name}.pt"
        torch.save(dict(name=name, state={k: v.cpu() for k, v in net.state_dict().items()},
                        labels=LABELS, size=SIZE, temperature=temperature, threshold=threshold,
                        blur_floor=blur_floor), checkpoint)
        result["checkpoint_bytes"] = checkpoint.stat().st_size

    report = dict(selected=winner, device=str(device), torch=str(torch.__version__), seed=SEED,
                  size=SIZE, labels=LABELS, models=results)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Selected {winner} by validation macro F1", flush=True)


if __name__ == "__main__":
    main()
