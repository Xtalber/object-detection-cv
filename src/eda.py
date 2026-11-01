"""Exploratory Data Analysis for Penn-Fudan Pedestrian Object Detection."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def run_eda(samples: list[dict], figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    box_counts = [len(s["boxes"]) for s in samples]
    widths, heights = [], []
    for s in samples[:50]:
        with Image.open(s["image_path"]) as im:
            w, h = im.size
            widths.append(w)
            heights.append(h)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(box_counts, bins=range(1, max(box_counts) + 2), color="#2563eb", edgecolor="white", align="left")
    ax.set_title("Pedestrians per Image Distribution")
    ax.set_xlabel("Bounding Boxes per Image")
    ax.set_ylabel("Image Count")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_boxes_per_image.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(widths, heights, alpha=0.7, color="#0ea5e9")
    ax.set_title("Image Resolution Distribution (Sample)")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_resolutions.png", dpi=150)
    plt.close(fig)

    return {
        "n_images": len(samples),
        "total_boxes": sum(box_counts),
        "avg_boxes_per_image": round(sum(box_counts) / max(1, len(samples)), 3),
    }
