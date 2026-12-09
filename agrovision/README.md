# AgroVision AI

AgroVision is an experimental single-leaf classifier for tomato and maize. The six output classes cover healthy leaves for both crops, common rust and northern leaf blight for maize, and early and late blight for tomato.

**Research prototype.** Use `adapted.pt` for the current demo. The adapted model uses PlantDoc training examples and learns an unsupported category. See the [same-split comparison](adaptation.md) for measured accuracy, false acceptance, and limitations.

## Run a prediction

On Windows, run `python predict.py` from this folder to open a photo picker. Choose a clear tomato or maize leaf photo. The terminal shows the result and the path to the overlay for accepted predictions. In VS Code, opening `predict.py` and choosing **Run Python File** does the same with the selected interpreter. Prediction needs the checkpoint and your photo. The training images are needed only for retraining.

Use Python 3.12. The commands below assume PowerShell and the extracted project directory.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe predict.py adapted.pt path\to\leaf.jpg --explain explanation
```

The predictor returns JSON. For accepted predictions, the optional explanation directory contains the original, heatmap, and overlay. Capture one leaf in focus. Treat accepted outputs as prompts for further inspection. Confidence measures the model's score for the supported labels, and field performance is reported separately.

## Model files and evaluation

- `adapted.pt` is the trained checkpoint used to predict conditions from your photos.
- `mobilenet.pt` is the original MobileNetV3 checkpoint used as the reference in the field adaptation experiment.
- The [learning curves](learning-curves.png) and [confusion matrices](confusion-matrices.png) are evaluation charts. The small CNN's results remain in [evaluation.md](evaluation.md) and [metrics.json](metrics.json). Running `train.py` regenerates its checkpoint.

PyTorch checkpoints are binary model weights. Use them with `predict.py`.

## Reproduce the comparison

```powershell
.venv\Scripts\python.exe prepare.py data --cap 160
curl.exe -fL https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth -o mobilenet-imagenet.pth
.venv\Scripts\python.exe train.py data reproduced --weights mobilenet-imagenet.pth
Copy-Item data/audit.json reproduced/
.venv\Scripts\python.exe report.py reproduced
```

To reproduce the field adaptation, run this after the original comparison:

```powershell
.venv\Scripts\python.exe adapt.py data reproduced --weights mobilenet-imagenet.pth --reference reproduced/mobilenet.pt
```

The preparation script pins GitHub revisions, caps the controlled dataset at 160 randomly selected images per class, and records grouping and split decisions. It checks for exact duplicates and groups perceptually similar images with published leaf IDs when available. The original comparison keeps PlantDoc outside training, selection, and calibration. Field adaptation uses its own documented PlantDoc splits. The supported external set lacks a healthy-maize class. The unknown-crop stress set uses PlantDoc apple, grape, and soybean examples.

Inputs are padded to a square without stretching or center cropping, then resized to 128 pixels for a CPU-friendly experiment. Training uses horizontal flips and mild color jitter to expose the models to modest variation. The CNN samples augmentation each epoch. MobileNetV3 Small extracts a single seeded augmented view per training image and caches the frozen backbone features. Its classification head is trained on our crop–condition labels. Both runs use AdamW and stop after four epochs without improvement in validation macro F1. The training split is close to balanced after the per-class cap, so this comparison uses unweighted cross-entropy. The evaluation includes simulated blur and dimming, selective prediction coverage, and false acceptances for unsupported plants. Size is serialized checkpoint size and latency measures only the model's forward pass.

Severity requires a separate annotated study. The result schema returns an empty severity value. Follow-up milestones include independently photographed field validation, true multi-leaf and non-leaf testing, backbone fine-tuning, and the web application.

## Dataset and weight provenance

- PlantVillage color images and leaf metadata are from the authors' repository at the revision in the audit. The authors' Hugging Face card lists CC BY-SA 3.0. Cite Mohanty, Hughes, and Salathé (2016). [Repository](https://github.com/spMohanty/PlantVillage-Dataset) · [Dataset card](https://huggingface.co/datasets/mohanty/PlantVillage) · [Paper](https://doi.org/10.3389/fpls.2016.01419)
- Cropped PlantDoc is from the revision in the audit. The repository lists CC BY 4.0. The photos were collected from the web. Verify the image source and rights before republishing photos. Cite Singh et al. (2020). [Repository](https://github.com/pratikkayal/PlantDoc-Dataset) · [Paper](https://arxiv.org/abs/1911.10317)
- MobileNetV3 Small uses the Torchvision ImageNet initialization. [Torchvision model and weight documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_small.html)
