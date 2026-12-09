# AgroVision field adaptation

Use `adapted.pt` for the research demo. It uses the same MobileNetV3 backbone and 128 px input as the original model, with a new classification head trained on PlantVillage, a development subset of PlantDoc, and examples of unsupported crops. Class weighting limits the influence of uneven training counts.

| Metric on the same evaluation images | Original MobileNetV3 | Adapted MobileNetV3 |
| --- | ---: | ---: |
| PlantDoc accuracy, 111 images | 36.0% | 70.3% |
| PlantDoc macro F1, five supported classes | 0.320 | 0.682 |
| PlantDoc coverage after abstention | 107/111 (96.4%) | 91/111 (82.0%) |
| PlantDoc error among answered cases | 67/107 (62.6%) | 20/91 (22.0%) |
| PlantVillage accuracy, 141 images | 93.6% | 94.3% |
| PlantVillage macro F1, six supported classes | 0.936 | 0.943 |
| Unsupported examples from apple, grape, and soybean accepted | 24/24 | 2/24 |
| Previously unseen peach, raspberry, and strawberry examples accepted | 73/75 | 16/75 |

The original and adapted models were tested on the same files. Of the 551 deduplicated PlantDoc examples in the original benchmark, 329 were used for adaptation, 111 for development, and 111 for testing. The original benchmark had already reported aggregate results over the full pool. The new PlantDoc test therefore measures performance on examples held out from this adaptation, within a previously studied source. Healthy maize has no matched PlantDoc evaluation class.

The unsupported apple, grape, and soybean test images were held out, with other images of those crops used to teach the unsupported class. Peach, raspberry, and strawberry were absent from that training and from threshold selection. The separate 75-image sample from those species was screened using exact and perceptual hashes. The adapted model accepted 7/25 peach, 8/25 raspberry, and 1/25 strawberry images.

The confidence threshold was selected on development images to constrain false acceptance of unsupported examples. The resulting accepted predictions still included 20 errors on 91 PlantDoc photos. The project remains a controlled demo. A local, independently collected field test and more coverage of unsupported inputs are needed before making reliability claims.

See [adaptation-metrics.json](adaptation-metrics.json) for per-class metrics, confusions, learning history, and the settings used. The prediction confidence reflects the model's score, and Grad-CAM shows which regions influenced it. Severity is unestimated.
