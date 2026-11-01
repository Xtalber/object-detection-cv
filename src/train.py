"""Pretrained Faster R-CNN MobileNetV3 evaluation on Penn-Fudan Pedestrian Dataset."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.transforms.functional import to_tensor


def _iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def train_and_evaluate(eval_samples: list[dict], models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    model.eval()

    tp, fp, fn = 0, 0, 0
    ious = []
    sample_vis = None

    with torch.no_grad():
        for idx, item in enumerate(eval_samples):
            img = Image.open(item["image_path"]).convert("RGB")
            tensor = to_tensor(img)
            out = model([tensor])[0]
            # COCO class 1 == person
            keep = (out["labels"] == 1) & (out["scores"] >= 0.5)
            pred_boxes = out["boxes"][keep].cpu().numpy().tolist()
            gt_boxes = item["boxes"]

            matched_gt = set()
            for pb in pred_boxes:
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(gt_boxes):
                    if j in matched_gt:
                        continue
                    v = _iou(pb, gb)
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= 0.5 and best_j >= 0:
                    tp += 1
                    matched_gt.add(best_j)
                    ious.append(best_iou)
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched_gt)
            if idx == 0:
                sample_vis = (img, gt_boxes, pred_boxes)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    mean_iou = float(np.mean(ious)) if ious else 0.0

    results = {
        "FasterRCNN_MobileNetV3": {
            "precision_at_iou50": round(precision, 4),
            "recall_at_iou50": round(recall, 4),
            "f1_at_iou50": round(f1, 4),
            "mean_matched_iou": round(mean_iou, 4),
        }
    }

    if sample_vis is not None:
        img, gt_boxes, pred_boxes = sample_vis
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(img)
        for b in gt_boxes:
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], linewidth=2, edgecolor="lime", facecolor="none"))
        for b in pred_boxes:
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], linewidth=2, edgecolor="red", linestyle="--", facecolor="none"))
        ax.set_title("Sample Detection (Green=GT, Red=Predicted)")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(figures_dir / "detection_sample.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(["Precision@0.5", "Recall@0.5", "F1@0.5", "Mean IoU"], [precision, recall, f1, mean_iou], color="#2563eb")
    ax.set_ylim(0, 1.05)
    ax.set_title("Object Detection Evaluation Metrics")
    fig.tight_layout()
    fig.savefig(figures_dir / "detection_metrics.png", dpi=150)
    plt.close(fig)

    return {"best_model": "FasterRCNN_MobileNetV3", "models": results}
