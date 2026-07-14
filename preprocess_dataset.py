"""
OHRC Dataset Preprocessing Pipeline
=====================================
Pipeline: Grayscale → NLM Denoising (h=15) → CLAHE (clip=2.0) → Save

Folder structure expected:
    D:/Projects/OHRC/
    ├── dataset/          ← your 19 raw images go here
    ├── preprocessed/     ← this script creates it and saves results here
    │   ├── images/       ← processed .png files
    │   └── reports/      ← per-image metric CSVs + summary
    └── preprocess_dataset.py  ← this file

Run:
    python preprocess_dataset.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')   # no GUI needed — saves files directly
import os
import csv
import time
from pathlib import Path

# ── CONFIG — change paths here if needed ──────────────────────────────────────
DATASET_DIR    = r"D:\Projects\OHRC\dataset"
OUTPUT_DIR     = r"D:\Projects\OHRC\preprocessed"
NLM_H          = 15       # decided from testing
CLAHE_CLIP     = 2.0      # decided from testing
CLAHE_TILE     = (8, 8)   # standard tile size
SUPPORTED_EXT  = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".img"}
# ──────────────────────────────────────────────────────────────────────────────


def residual_noise(img: np.ndarray) -> float:
    """Correct noise estimate — std of high-frequency residual."""
    smooth = cv2.GaussianBlur(img, (5, 5), 0)
    return float(np.std(img.astype(np.float32) - smooth.astype(np.float32)))


def edge_strength(img: np.ndarray) -> float:
    """Mean Sobel gradient magnitude — proxy for detail preservation."""
    sx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(sx**2 + sy**2)))


def preprocess(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Full preprocessing pipeline.
    Returns (gray_original, preprocessed_gray).
    """
    # Step 1 — convert to grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Step 2 — NLM denoising (h=15 preserves edges, confirmed in testing)
    denoised = cv2.fastNlMeansDenoising(
        gray, None,
        h=NLM_H,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # Step 3 — CLAHE for local contrast enhancement (PSR dark region detail)
    clahe   = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    enhanced = clahe.apply(denoised)

    return gray, enhanced


def save_comparison_figure(gray, enhanced, filename, out_path):
    """Save a 3-panel comparison: original | preprocessed | difference heatmap."""
    diff = cv2.absdiff(gray, enhanced).astype(np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(gray,     cmap='gray', vmin=0, vmax=255)
    axes[0].set_title("Original (grayscale)", fontsize=11)
    axes[0].axis('off')

    axes[1].imshow(enhanced, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title(f"Preprocessed\n(NLM h={NLM_H} → CLAHE clip={CLAHE_CLIP})", fontsize=11)
    axes[1].axis('off')

    im = axes[2].imshow(diff, cmap='hot', vmin=0, vmax=50)
    axes[2].set_title("Difference heatmap\n(bright = CLAHE changed this region)", fontsize=11)
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.suptitle(f"Preprocessing result — {filename}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()


def save_histogram_figure(gray, enhanced, filename, out_path):
    """Save before/after histogram — shows CLAHE effect on dark PSR pixels."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, img, title, color in [
        (axes[0], gray,     "Original",      "steelblue"),
        (axes[1], enhanced, "Preprocessed",  "darkorange"),
    ]:
        ax.hist(img.ravel(), bins=256, range=[0, 256], color=color, alpha=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Pixel Intensity", fontsize=9)
        ax.set_ylabel("Frequency",       fontsize=9)
        ax.axvline(np.mean(img), color='red',   linestyle='--', linewidth=1,
                   label=f"mean={np.mean(img):.1f}")
        ax.axvline(np.median(img), color='green', linestyle='--', linewidth=1,
                   label=f"median={np.median(img):.1f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Intensity histogram — {filename}", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()


def main():
    # ── Setup output folders ──────────────────────────────────────────────────
    images_dir  = Path(OUTPUT_DIR) / "images"
    reports_dir = Path(OUTPUT_DIR) / "reports"
    figures_dir = Path(OUTPUT_DIR) / "figures"
    hist_dir    = Path(OUTPUT_DIR) / "histograms"

    for d in [images_dir, reports_dir, figures_dir, hist_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Collect image files ───────────────────────────────────────────────────
    dataset_path = Path(DATASET_DIR)
    image_files  = sorted([
        f for f in dataset_path.iterdir()
        if f.suffix.lower() in SUPPORTED_EXT
    ])

    if not image_files:
        print(f"ERROR: No images found in {DATASET_DIR}")
        print(f"       Supported extensions: {SUPPORTED_EXT}")
        return

    print(f"Found {len(image_files)} images in {DATASET_DIR}")
    print(f"Pipeline: Grayscale → NLM h={NLM_H} → CLAHE clip={CLAHE_CLIP}")
    print("=" * 70)

    # ── CSV header ────────────────────────────────────────────────────────────
    csv_path = reports_dir / "preprocessing_metrics.csv"
    csv_rows = []

    # ── Process each image ────────────────────────────────────────────────────
    for i, img_path in enumerate(image_files, 1):
        t_start = time.time()
        print(f"[{i:02d}/{len(image_files)}] {img_path.name} ...", end=" ", flush=True)

        # Load
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print("FAILED to load — skipping")
            continue

        # Preprocess
        gray, enhanced = preprocess(img_bgr)

        # Metrics
        orig_rn = residual_noise(gray)
        proc_rn = residual_noise(enhanced)
        orig_es = edge_strength(gray)
        proc_es = edge_strength(enhanced)
        orig_mean = float(np.mean(gray))
        proc_mean = float(np.mean(enhanced))

        # Save processed image
        out_img_path = images_dir / img_path.name
        cv2.imwrite(str(out_img_path), enhanced)

        # Save comparison figure
        save_comparison_figure(
            gray, enhanced,
            img_path.name,
            figures_dir / (img_path.stem + "_comparison.png")
        )

        # Save histogram
        save_histogram_figure(
            gray, enhanced,
            img_path.name,
            hist_dir / (img_path.stem + "_histogram.png")
        )

        elapsed = time.time() - t_start

        # Collect CSV row
        csv_rows.append({
            "filename"       : img_path.name,
            "shape_h"        : gray.shape[0],
            "shape_w"        : gray.shape[1],
            "orig_mean"      : round(orig_mean, 3),
            "proc_mean"      : round(proc_mean, 3),
            "orig_residual_noise" : round(orig_rn, 3),
            "proc_residual_noise" : round(proc_rn, 3),
            "noise_change_pct"    : round((proc_rn - orig_rn) / orig_rn * 100, 2),
            "orig_edge_strength"  : round(orig_es, 3),
            "proc_edge_strength"  : round(proc_es, 3),
            "edge_change_pct"     : round((proc_es - orig_es) / orig_es * 100, 2),
            "time_sec"       : round(elapsed, 2),
        })

        print(f"done ({elapsed:.1f}s) | noise {orig_rn:.1f}→{proc_rn:.1f} | "
              f"edges {orig_es:.1f}→{proc_es:.1f}")

    # ── Write CSV ─────────────────────────────────────────────────────────────
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)

        # ── Print summary ─────────────────────────────────────────────────────
        print()
        print("=" * 70)
        print("PREPROCESSING COMPLETE")
        print("=" * 70)
        print(f"  Images processed : {len(csv_rows)} / {len(image_files)}")
        print(f"  Output images    : {images_dir}")
        print(f"  Comparison figs  : {figures_dir}")
        print(f"  Histograms       : {hist_dir}")
        print(f"  Metrics CSV      : {csv_path}")
        print()

        # Aggregate stats
        avg_noise_change = np.mean([r["noise_change_pct"] for r in csv_rows])
        avg_edge_change  = np.mean([r["edge_change_pct"]  for r in csv_rows])
        total_time       = sum(r["time_sec"] for r in csv_rows)
        print(f"  Avg noise change : {avg_noise_change:+.2f}%")
        print(f"  Avg edge change  : {avg_edge_change:+.2f}%")
        print(f"  Total time       : {total_time:.1f}s")
        print("=" * 70)
        print()
        print("NEXT STEP → open Phase 3 (thresholding) notebook")
        print("  Use images from:", images_dir)


if __name__ == "__main__":
    main()
