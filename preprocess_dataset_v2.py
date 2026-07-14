"""
OHRC Dataset Preprocessing Pipeline — v2 (Split Pipeline)
===========================================================
Two separate pipelines based on image type:

  CLEAN images  (12): NLM h=15 → CLAHE clip=2.0  (validated from testing)
  ARTIFACT images (7): Stripe correction → mild Gaussian → CLAHE clip=1.0

Artifact images have CCD vertical striping. CLAHE clip=2.0 amplifies those
stripes (edge strength dropped up to -64% in v1). This version corrects
stripes first, then applies conservative enhancement.

Detected from v1 preprocessing metrics (edge drop > 15% = artifact):
  CLEAN    (12): 20210331, 20210405, 20211026, 20220914, 20230227,
                 20230506, 20230602, 20230823, 20240229, 20240315,
                 20200229, 20200824
  ARTIFACT  (7): 20211228, 20220128, 20220321, 20230314, 20230920,
                 20231004, 20240425

Output folder structure:
  preprocessed_v2/
  ├── clean/          ← 12 images, NLM + CLAHE pipeline
  ├── artifact/       ← 7 images, stripe-corrected pipeline
  ├── figures/        ← comparison figures (original | v1 | v2)
  ├── histograms/     ← before/after histograms
  └── reports/
      └── preprocessing_v2_metrics.csv

Run:
    python preprocess_dataset_v2.py
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import time
from pathlib import Path

# ── CONFIG ─────────────────────────────────────────────────────────────────────
DATASET_DIR       = r"D:\Projects\OHRC\dataset"
PREPROCESSED_V1   = r"D:\Projects\OHRC\preprocessed\images"   # v1 outputs to compare against
OUTPUT_DIR        = r"D:\Projects\OHRC\preprocessed_v2"

# Clean pipeline params (unchanged from v1 — validated)
NLM_H             = 15
CLAHE_CLIP_CLEAN  = 2.0
CLAHE_TILE        = (8, 8)

# Artifact pipeline params
CLAHE_CLIP_ARTIFACT = 1.0    # conservative — don't amplify stripe edges
GAUSSIAN_KERNEL     = (3, 3) # mild blur for artifact images — 3x3 not 5x5

# Exact classification from v1 metrics (edge drop > 15% after CLAHE)
ARTIFACT_IMAGES = {
    "ch2_ohr_ncp_20211228T2209123959_b_brw_d18.png",   # edge drop -29.2%
    "ch2_ohr_ncp_20220128T0018149733_b_brw_d18.png",   # edge drop -51.7%
    "ch2_ohr_ncp_20220321T0525225877_b_brw_hw1.png",   # edge drop -37.2%
    "ch2_ohr_ncp_20230314T2248163763_b_brw_d32.png",   # edge drop -64.0%
    "ch2_ohr_ncp_20230920T0012433743_b_brw_d18.png",   # edge drop -40.3%
    "ch2_ohr_ncp_20231004T0406038822_b_brw_d18.png",   # edge drop -42.8%
    "ch2_ohr_ncp_20240425T1603031918_b_brw_d18.png",   # edge drop -37.8%
}
# ──────────────────────────────────────────────────────────────────────────────


# ── Metric helpers (same as v1 — consistent measurement) ─────────────────────

def residual_noise(img: np.ndarray) -> float:
    smooth = cv2.GaussianBlur(img, (5, 5), 0)
    return float(np.std(img.astype(np.float32) - smooth.astype(np.float32)))


def edge_strength(img: np.ndarray) -> float:
    sx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(sx**2 + sy**2)))


# ── Pipeline A: Clean images ──────────────────────────────────────────────────

def preprocess_clean(gray: np.ndarray) -> np.ndarray:
    """
    Validated pipeline for clean crater terrain images.
    NLM h=15 preserves edge strength while removing minor noise.
    CLAHE clip=2.0 enhances local contrast in PSR dark regions.
    """
    denoised = cv2.fastNlMeansDenoising(
        gray, None,
        h=NLM_H,
        templateWindowSize=7,
        searchWindowSize=21
    )
    clahe    = cv2.createCLAHE(clipLimit=CLAHE_CLIP_CLEAN, tileGridSize=CLAHE_TILE)
    enhanced = clahe.apply(denoised)
    return enhanced


# ── Pipeline B: Artifact images ───────────────────────────────────────────────

def correct_stripes(gray: np.ndarray) -> np.ndarray:
    """
    Corrects vertical CCD stripe artifacts by normalising each column
    relative to the image's global mean row profile.

    Method:
      1. Compute each column's mean intensity
      2. Compute the global mean of those column means
      3. Subtract per-column deviation from global column mean
      This flattens column-level brightness offsets without touching
      real surface features (which vary both horizontally and vertically).
    """
    img_float   = gray.astype(np.float32)

    # Per-column mean — captures the stripe pattern
    col_means   = np.mean(img_float, axis=0)          # shape (W,)
    global_mean = np.mean(col_means)                  # scalar

    # Correction: shift each column so all columns share the global mean
    correction  = col_means - global_mean             # shape (W,)
    corrected   = img_float - correction[np.newaxis, :]  # broadcast over rows

    # Clip to valid uint8 range and return
    corrected   = np.clip(corrected, 0, 255).astype(np.uint8)
    return corrected


def preprocess_artifact(gray: np.ndarray) -> np.ndarray:
    """
    Pipeline for CCD-artifact-corrupted images.
    Step 1: Column-wise stripe correction
    Step 2: Mild Gaussian blur (3x3) — softer than NLM, avoids amplifying
            any residual stripe pattern that NLM's patch-matching would spread
    Step 3: Conservative CLAHE clip=1.0 — enhance real terrain without
            re-amplifying any remaining column variation
    """
    # Step 1 — stripe correction
    stripe_corrected = correct_stripes(gray)

    # Step 2 — mild Gaussian (3x3, not 5x5 — keep it gentle)
    denoised = cv2.GaussianBlur(stripe_corrected, GAUSSIAN_KERNEL, 0)

    # Step 3 — conservative CLAHE
    clahe    = cv2.createCLAHE(clipLimit=CLAHE_CLIP_ARTIFACT, tileGridSize=CLAHE_TILE)
    enhanced = clahe.apply(denoised)

    return enhanced


# ── Visualisation helpers ─────────────────────────────────────────────────────

def save_comparison_figure(gray, v1, v2, fname, pipeline_label, out_path):
    """3-panel: original | v1 result | v2 result with improvement annotation."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    v1_es = edge_strength(v1)
    v2_es = edge_strength(v2)
    v1_rn = residual_noise(v1)
    v2_rn = residual_noise(v2)
    edge_improvement = (v2_es - v1_es) / (v1_es + 1e-6) * 100

    axes[0].imshow(gray, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title("Original (grayscale)", fontsize=11)
    axes[0].axis('off')

    axes[1].imshow(v1, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title(
        f"v1 preprocessing\n(NLM h=15 → CLAHE clip=2.0)\n"
        f"edges={v1_es:.1f}  noise={v1_rn:.1f}",
        fontsize=10
    )
    axes[1].axis('off')

    axes[2].imshow(v2, cmap='gray', vmin=0, vmax=255)
    axes[2].set_title(
        f"v2 preprocessing — {pipeline_label}\n"
        f"edges={v2_es:.1f}  noise={v2_rn:.1f}\n"
        f"edge improvement: {edge_improvement:+.1f}%",
        fontsize=10,
        color='darkgreen' if edge_improvement > 0 else 'darkred'
    )
    axes[2].axis('off')

    plt.suptitle(f"Preprocessing v1 vs v2 — {fname}", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()


def save_histogram(gray, v1, v2, pipeline_label, fname, out_path):
    """Before/after histogram showing how each pipeline shifts the distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, img, title, color in [
        (axes[0], gray, "Original",          "steelblue"),
        (axes[1], v1,  "v1 (CLAHE clip=2.0)", "darkorange"),
        (axes[2], v2,  f"v2 ({pipeline_label})", "seagreen"),
    ]:
        ax.hist(img.ravel(), bins=256, range=[0, 256], color=color, alpha=0.8)
        ax.axvline(np.mean(img),   color='red',   linestyle='--', lw=1,
                   label=f"mean={np.mean(img):.1f}")
        ax.axvline(np.median(img), color='black', linestyle='--', lw=1,
                   label=f"median={np.median(img):.1f}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Pixel Intensity", fontsize=9)
        ax.set_ylabel("Frequency", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"Histogram comparison — {fname}", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Setup output directories
    clean_dir   = Path(OUTPUT_DIR) / "clean"
    artifact_dir = Path(OUTPUT_DIR) / "artifact"
    figures_dir = Path(OUTPUT_DIR) / "figures"
    hist_dir    = Path(OUTPUT_DIR) / "histograms"
    reports_dir = Path(OUTPUT_DIR) / "reports"

    for d in [clean_dir, artifact_dir, figures_dir, hist_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Collect all dataset images
    dataset_path = Path(DATASET_DIR)
    image_files  = sorted([
        f for f in dataset_path.iterdir()
        if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    ])

    if not image_files:
        print(f"ERROR: No images found in {DATASET_DIR}")
        return

    print(f"Found {len(image_files)} images")
    print(f"  Clean images    : {len(image_files) - len(ARTIFACT_IMAGES)}")
    print(f"  Artifact images : {len(ARTIFACT_IMAGES)}")
    print()
    print(f"  {'Image':<55} | Pipeline | v1 edges | v2 edges | improvement")
    print("=" * 105)

    csv_rows = []

    for img_path in image_files:
        t_start   = time.time()
        fname     = img_path.name
        is_artifact = fname in ARTIFACT_IMAGES

        # Load original
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  FAILED to load: {fname}")
            continue
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Load v1 preprocessed (for comparison figure)
        v1_path = Path(PREPROCESSED_V1) / fname
        v1 = cv2.imread(str(v1_path), cv2.IMREAD_GRAYSCALE)
        if v1 is None:
            # v1 might not exist for all — fall back to original
            v1 = gray.copy()

        # Apply the appropriate pipeline
        if is_artifact:
            v2             = preprocess_artifact(gray)
            pipeline_label = f"stripe_corr → Gauss(3×3) → CLAHE clip={CLAHE_CLIP_ARTIFACT}"
            pipeline_short = "ARTIFACT"
            save_dir       = artifact_dir
        else:
            v2             = preprocess_clean(gray)
            pipeline_label = f"NLM h={NLM_H} → CLAHE clip={CLAHE_CLIP_CLEAN}"
            pipeline_short = "CLEAN"
            save_dir       = clean_dir

        # Metrics
        orig_es = edge_strength(gray)
        v1_es   = edge_strength(v1)
        v2_es   = edge_strength(v2)
        orig_rn = residual_noise(gray)
        v1_rn   = residual_noise(v1)
        v2_rn   = residual_noise(v2)
        improvement = (v2_es - v1_es) / (v1_es + 1e-6) * 100

        # Save processed image
        cv2.imwrite(str(save_dir / fname), v2)

        # Save comparison and histogram
        save_comparison_figure(
            gray, v1, v2, fname, pipeline_short,
            figures_dir / (Path(fname).stem + "_v1v2_compare.png")
        )
        save_histogram(
            gray, v1, v2, pipeline_short, fname,
            hist_dir / (Path(fname).stem + "_histogram.png")
        )

        elapsed = time.time() - t_start

        # CSV row
        csv_rows.append({
            "filename"        : fname,
            "pipeline"        : pipeline_short,
            "is_artifact"     : is_artifact,
            "orig_edge"       : round(orig_es, 2),
            "v1_edge"         : round(v1_es, 2),
            "v2_edge"         : round(v2_es, 2),
            "edge_improvement": round(improvement, 2),
            "orig_noise"      : round(orig_rn, 2),
            "v1_noise"        : round(v1_rn, 2),
            "v2_noise"        : round(v2_rn, 2),
            "time_sec"        : round(elapsed, 2),
        })

        flag = " ✓" if improvement > 0 else " ✗"
        print(
            f"  [{pipeline_short:<8}] {fname:<50} | "
            f"v1={v1_es:6.1f} | v2={v2_es:6.1f} | {improvement:+.1f}%{flag}"
        )

    # Write CSV
    csv_path = reports_dir / "preprocessing_v2_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)

    # Summary
    clean_rows    = [r for r in csv_rows if not r["is_artifact"]]
    artifact_rows = [r for r in csv_rows if r["is_artifact"]]

    print()
    print("=" * 105)
    print("PREPROCESSING v2 COMPLETE")
    print("=" * 105)
    print(f"  Clean images processed    : {len(clean_rows)}")
    print(f"  Artifact images processed : {len(artifact_rows)}")
    print()

    if artifact_rows:
        avg_art_improvement = np.mean([r["edge_improvement"] for r in artifact_rows])
        print(f"  Artifact pipeline avg edge improvement vs v1 : {avg_art_improvement:+.1f}%")
        print(f"  (positive = stripe correction helped, stripes are less dominant)")

    avg_clean_improvement = np.mean([r["edge_improvement"] for r in clean_rows])
    print(f"  Clean pipeline avg edge change vs v1         : {avg_clean_improvement:+.1f}%")
    print(f"  (near 0% expected — same pipeline, just confirming stability)")
    print()
    print(f"  Clean images saved to    : {clean_dir}")
    print(f"  Artifact images saved to : {artifact_dir}")
    print(f"  Comparison figures       : {figures_dir}")
    print(f"  Histograms               : {hist_dir}")
    print(f"  Metrics CSV              : {csv_path}")
    print()
    print("  NEXT STEP: open phase3_thresholding.ipynb")
    print("  Use CLEAN images from   :", clean_dir)
    print("  Use ARTIFACT images from:", artifact_dir, "(treat results with caution)")


if __name__ == "__main__":
    main()
