"""Run a trained checkpoint and optionally render a Grad-CAM explanation."""
import argparse
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--explain", type=Path)
    args = parser.parse_args()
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
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
