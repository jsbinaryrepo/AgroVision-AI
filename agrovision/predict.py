"""Run a trained checkpoint and optionally render a Grad-CAM explanation."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from train import LABELS, NORMALIZE, SIZE, build, canvas, quality, read_image


def explain(network, inputs, target, original, output):
    features = network.features(inputs)
    logits = network.classifier(network.avgpool(features).flatten(1))
    gradients = torch.autograd.grad(logits[0, target], features)[0]
    heat = (features * gradients.mean(dim=(2, 3), keepdim=True)).sum(dim=1)[0].relu()
    heat = (heat / heat.max().clamp_min(1e-8)).detach().numpy()
    heat = Image.fromarray(np.uint8(heat * 255)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    fitted = ImageOps.contain(original, (SIZE, SIZE), Image.Resampling.BILINEAR)
    left, top = round((SIZE - fitted.width) / 2), round((SIZE - fitted.height) / 2)
    heat = heat.crop((left, top, left + fitted.width, top + fitted.height))
    heat = heat.resize(original.size, Image.Resampling.BILINEAR)
    colored = ImageOps.colorize(heat, "#142c70", "#fff066", mid="#e24030")
    alpha = heat.point(lambda value: int(value * 0.65))
    output.mkdir(parents=True, exist_ok=True)
    original.save(output / "original.png")
    colored.save(output / "heatmap.png")
    Image.composite(colored, original, alpha).save(output / "overlay.png")


def choose_image():
    script = """
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = 'Choose a tomato or maize leaf photo'
$dialog.Filter = 'Photos (*.jpg;*.jpeg;*.png;*.webp)|*.jpg;*.jpeg;*.png;*.webp|All files (*.*)|*.*'
try {
    if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
        Write-Output $dialog.FileName
    }
} finally {
    $dialog.Dispose()
}
"""
    selection = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
        check=True, capture_output=True, encoding="utf-8",
    ).stdout.strip()
    return Path(selection) if selection else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path(__file__).with_name("adapted.pt"))
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--explain", type=Path)
    args = parser.parse_args()
    if args.image is None:
        if os.name != "nt":
            parser.error("Provide a path to a leaf photo.")
        try:
            args.image = choose_image()
        except (OSError, subprocess.CalledProcessError):
            parser.error("Could not open the photo picker. Provide the full path to a leaf photo.")
        if args.image is None:
            print("No photo selected.")
            return
        if args.explain is None:
            args.explain = Path(__file__).with_name("explanation")
    if not args.image.is_file():
        parser.error(f"Photo not found: {args.image}")
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["labels"] != LABELS or saved["size"] != SIZE:
        raise ValueError("Checkpoint label order or input size differs from this code.")
    unknown_class = saved.get("unknown_class")
    classes = len(LABELS) + int(unknown_class is not None)
    network = build(saved["name"], classes=classes).eval()
    network.load_state_dict(saved["state"])
    try:
        image = read_image(args.image)
    except (OSError, ValueError, Image.DecompressionBombError):
        print(json.dumps({"status": "abstained", "reason": "unreadable image"}))
        return
    inputs = NORMALIZE(canvas(image)).unsqueeze(0)
    with torch.no_grad():
        scores = (network(inputs)[0] / saved["temperature"]).softmax(0)
        score, index = scores.max(0)
    if unknown_class is not None and int(index) == unknown_class:
        result = dict(status="abstained", reason="possibly unsupported crop",
                      message="AgroVision supports tomato and maize. Try a clear photo of one supported leaf.")
    elif min(image.size) < 64 or quality(image) < saved["blur_floor"] or score < saved["threshold"]:
        result = dict(status="abstained",
                      message="I cannot confidently identify this image. Please upload a clearer image of one leaf.")
    else:
        crop, condition = LABELS[index].split("___", maxsplit=1)
        result = dict(status="experimental_prediction", crop=crop, condition=condition,
                      appears_healthy=condition == "healthy", confidence=float(score),
                      severity=None, message="Research prototype. The model can accept unfamiliar crops and make high-confidence errors.")
        if args.explain:
            explain(network, inputs, index, image, args.explain)
            result["explanation"] = "The heatmap highlights regions that influenced the prediction."
            result["overlay_path"] = str((args.explain / "overlay.png").resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
