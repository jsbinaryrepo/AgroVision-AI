# AgroVision AI evaluation

**Selected checkpoint:** `mobilenet.pt`, chosen by validation macro F1. Training and inference benchmarking used CPU and 128 px inputs.

| Model | Validation macro F1 | PlantVillage test accuracy | PlantVillage test macro F1 | PlantDoc accuracy | PlantDoc macro F1 | Median forward pass | Checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.829 | 83.7% | 0.833 | 30.7% | 0.241 | 4.6 ms | 0.10 MB |
| mobilenet | 0.944 | 93.6% | 0.936 | 37.9% | 0.336 | 23.0 ms | 6.22 MB |

PlantDoc macro scores average the five mapped classes with test support. PlantVillage macro scores average six. Both models use a six-way classifier.

## Audit

| Crop and condition | Train | Validation | PlantVillage test | PlantDoc |
| --- | ---: | ---: | ---: | ---: |
| Corn (maize) / Common rust | 111 | 25 | 24 | 114 |
| Corn (maize) / Northern Leaf Blight | 112 | 24 | 24 | 185 |
| Corn (maize) / healthy | 112 | 24 | 24 | 0 |
| Tomato / Early blight | 106 | 31 | 23 | 83 |
| Tomato / Late blight | 110 | 26 | 24 | 106 |
| Tomato / healthy | 109 | 29 | 22 | 63 |

The audit matched 328 PlantVillage images to published leaf IDs and flagged 19 low-distance perceptual hash pairs. It removed 2 exact decoded duplicates, 14 within-PlantDoc repeats, 1 PlantDoc sample(s) grouped with PlantVillage, and 2 examples from ambiguous duplicate clusters. 0 source images failed decoding. Leaf IDs cover only part of the sample. Perceptual hashes can miss heavily cropped or transformed copies.

A sample review showed plain backgrounds in PlantVillage and variable framing, background foliage, and watermarks in PlantDoc. PlantVillage images were 256 × 256. The PlantDoc images ranged from 150 to 4,608 pixels wide and from 150 to 5,312 pixels high.

## Selected model by class

| PlantDoc class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Corn (maize) / Common rust | 114 | 0.481 | 0.333 | 0.394 |
| Corn (maize) / Northern Leaf Blight | 185 | 0.565 | 0.351 | 0.433 |
| Tomato / Early blight | 83 | 0.333 | 0.337 | 0.335 |
| Tomato / Late blight | 106 | 0.345 | 0.717 | 0.466 |
| Tomato / healthy | 63 | 0.167 | 0.032 | 0.053 |

The most frequent PlantDoc errors were:
- Corn (maize) / Northern Leaf Blight → Tomato / Late blight (48)
- Corn (maize) / Common rust → Corn (maize) / Northern Leaf Blight (48)
- Tomato / healthy → Tomato / Late blight (43)

## Abstention

| Evaluation set | Accepted | Total | Coverage | Error among accepted |
| --- | ---: | ---: | ---: | ---: |
| PlantVillage | 139 | 141 | 98.6% | 6.5% |
| PlantDoc | 515 | 551 | 93.5% | 60.8% |
| PlantDoc with simulated blur | 245 | 551 | 44.5% | 77.1% |
| PlantDoc with simulated dim lighting | 481 | 551 | 87.3% | 63.8% |

The model accepted **120 of 120** unsupported PlantDoc apple, grape, and soybean images. This stress test measures false acceptance on three unsupported crops with the same fixed thresholds.

The validation set was also used to fit temperature and choose confidence and sharpness thresholds. Grad-CAM indicates image regions that influenced the score. Severity requires separate lesion and leaf labels. Independently collected photos, multi-leaf images, and non-leaf inputs were outside this experiment.

The JSON report contains per-class support, precision, recall, F1, and confusion matrices for both models. Confusion matrix rows are true labels and columns are predictions, both in the JSON label order.
