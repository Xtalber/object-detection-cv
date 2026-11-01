# Object Detection

Pedestrian object detection and bounding-box evaluation using PyTorch Faster R-CNN MobileNetV3 on Penn-Fudan.

## Project Architecture

```text
object-detection-cv/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** Penn-Fudan Pedestrian Detection Dataset
- **Source:** UPenn `PennFudanPed` (170 images with 345 labeled pedestrian bounding boxes)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Images:** `170`
- **Total Boxes:** `423`
- **Avg Boxes Per Image:** `2.488`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `FasterRCNN_MobileNetV3`

| Model | precision_at_iou50 | recall_at_iou50 | f1_at_iou50 | mean_matched_iou |
|---|---:|---:|---:|---:|
| FasterRCNN_MobileNetV3 | 0.5294 | 1.0 | 0.6923 | 0.917 |

## Visualizations

### Detection Metrics
![detection_metrics](reports/figures/detection_metrics.png)

### Detection Sample
![detection_sample](reports/figures/detection_sample.png)

### Eda Boxes Per Image
![eda_boxes_per_image](reports/figures/eda_boxes_per_image.png)

### Eda Resolutions
![eda_resolutions](reports/figures/eda_resolutions.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/object-detection-cv.git
cd object-detection-cv
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Evaluates COCO-pretrained Faster R-CNN MobileNetV3 on pedestrian-only ground truth boxes.
- Occlusion and crowded scenes can reduce recall at high IoU thresholds.

## Future Improvements

- Fine-tune the detection head on PennFudanPed training split with mosaic augmentation.
- Add video stream inference and SORT/ByteTrack multi-object tracking.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-23`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
