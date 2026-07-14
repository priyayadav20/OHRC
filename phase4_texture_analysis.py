"""
Phase 4 — Texture Analysis for Ice Candidate Validation
=========================================================
Applies texture features to the thresholded candidate regions from Phase 3
to separate true high-albedo anomalies (potential ice / bright ejecta) from
false positives caused by crater walls and illumination gradients.

Pipeline per image:
  1. Load preprocessed image + Phase 3 binary mask
  2. Compute GLCM-based texture features (contrast, homogeneity, energy,
     correlation, ASM) inside and outside candidate regions
  3. Compute LBP (Local Binary Pattern) histograms per region
  4. Score each candidate region — ice candidates have low contrast,
     high homogeneity, high energy (smooth uniform patches)
  5. Save scored region CSV + overlay map with ice-score colour coding

Output folder:
  D:/Projects/OHRC/phase4_texture/
  ├── scored_masks/     ← colour-coded masks (green=high score, red=low)
  ├── overlays/         ← original + scored overlay side by side
  ├── lbp_hists/        ← LBP histogram plots per image (optional)
  └── reports/
      ├── texture_features.csv     ← per-region texture features
      ├── scored_regions.csv       ← per-region ice confidence score
      └── phase4_summary.csv       ← per-image summary stats

Run:
    python phase4_texture_analysis.py

Requirements:
    pip install opencv-python scikit-image numpy pandas matplotlib
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from skimage.measure import label, regionprops
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ─────────────────────────────────────────────────────────────────────
PREPROCESSED_DIR  = r"D:\Projects\OHRC\preprocessed_v2\clean"
MASKS_DIR         = r"D:\Projects\OHRC\thresholding_v2\masks"
ORIGINAL_DIR      = r"D:\Projects\OHRC\dataset"
OUTPUT_DIR        = r"D:\Projects\OHRC\phase4_texture"

GSD_METERS        = 0.25

# GLCM parameters
GLCM_DISTANCES    = [1, 2, 3]      # pixel distances for GLCM
GLCM_ANGLES       = [0, np.pi/4, np.pi/2, 3*np.pi/4]   # 4 directions → averaged
GLCM_LEVELS       = 256

# LBP parameters
LBP_RADIUS        = 3
LBP_N_POINTS      = 8 * LBP_RADIUS   # 24 points
LBP_METHOD        = 'uniform'

# Region filtering — same as Phase 3
MIN_REGION_AREA   = 50              # pixels

# Ice score thresholds for colour coding on overlays
# Tune these after inspecting the scored_regions.csv
ICE_SCORE_HIGH    = 0.7            # green   — strong candidate
ICE_SCORE_MED     = 0.45            # yellow  — uncertain
# below ICE_SCORE_MED                           # red     — likely false positive

# Missed artifact (same as Phase 3 — skip this image)
MISSED_ARTIFACTS = {
    "ch2_ohr_ncp_20240229T0134448062_b_brw_d18.png",
}
# ──────────────────────────────────────────────────────────────────────────────


# ── Setup output dirs ─────────────────────────────────────────────────────────
for sub in ['scored_masks', 'overlays', 'lbp_hists', 'reports']:
    Path(OUTPUT_DIR, sub).mkdir(parents=True, exist_ok=True)


# ── GLCM texture features ─────────────────────────────────────────────────────

def glcm_features(patch: np.ndarray) -> dict:
    """
    Compute GLCM texture features for a small image patch.
    The patch is quantized to 64 grey levels to keep the GLCM sparse
    and computation fast.

    Returns a dict of scalar features (averaged over distances and angles).
    Ice-like patches: low contrast, high homogeneity, high energy (uniform),
                      low correlation variance.
    """
    if patch.size < 9:
        # Too small for GLCM — return neutral values
        return {k: np.nan for k in
                ['contrast', 'homogeneity', 'energy', 'correlation', 'ASM']}

    # Quantize to 64 levels — reduces GLCM sparsity without losing texture info
    patch_q = (patch // 4).astype(np.uint8)   # 256 → 64 levels
    levels  = 64

    try:
        glcm = graycomatrix(
            patch_q,
            distances=GLCM_DISTANCES,
            angles=GLCM_ANGLES,
            levels=levels,
            symmetric=True,
            normed=True
        )
        return {
            'contrast'    : float(np.mean(graycoprops(glcm, 'contrast'))),
            'homogeneity' : float(np.mean(graycoprops(glcm, 'homogeneity'))),
            'energy'      : float(np.mean(graycoprops(glcm, 'energy'))),
            'correlation' : float(np.mean(graycoprops(glcm, 'correlation'))),
            'ASM'         : float(np.mean(graycoprops(glcm, 'ASM'))),
        }
    except Exception:
        return {k: np.nan for k in
                ['contrast', 'homogeneity', 'energy', 'correlation', 'ASM']}


# ── LBP features ─────────────────────────────────────────────────────────────

def lbp_features(patch: np.ndarray) -> dict:
    """
    Compute LBP histogram features for a patch.
    'uniform' LBP has (P*(P-1)+3) = 59 bins for P=24.
    Returns a small set of summary statistics over the histogram
    (not the full 59-bin vector) to keep the CSV readable.

    Ice patches tend to have concentrated LBP histograms (few uniform patterns)
    because the texture is smooth and repetitive.
    """
    if patch.size < 9:
        return {'lbp_uniformity': np.nan, 'lbp_entropy': np.nan,
                'lbp_dominant_bin_pct': np.nan}

    lbp = local_binary_pattern(patch, LBP_N_POINTS, LBP_RADIUS, LBP_METHOD)
    n_bins = LBP_N_POINTS + 2   # uniform pattern count
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins,
                            range=(0, n_bins), density=True)
    hist = hist + 1e-10   # avoid log(0)

    uniformity      = float(np.sum(hist ** 2))
    entropy         = float(-np.sum(hist * np.log2(hist)))
    dominant_bin_pct = float(np.max(hist) / np.sum(hist))

    return {
        'lbp_uniformity'       : round(uniformity, 6),
        'lbp_entropy'          : round(entropy, 4),
        'lbp_dominant_bin_pct' : round(dominant_bin_pct, 4),
    }


# ── Ice confidence score ──────────────────────────────────────────────────────

def ice_confidence_score(row: pd.Series) -> float:
    """
    Composite ice confidence score in [0, 1].

    Ice-like properties (each scored 0–1, then averaged with weights):
      1. High mean intensity (bright patch)              weight 0.30
      2. Low GLCM contrast   (smooth, not speckled)      weight 0.25
      3. High GLCM homogeneity                           weight 0.20
      4. High GLCM energy    (uniform texture)           weight 0.15
      5. Low LBP entropy     (few distinct patterns)     weight 0.10

    These weights are physically motivated but not calibrated against
    ground truth — treat the score as a relative ranking, not a probability.
    """
    scores = []

    # 1. Mean intensity — normalise to [0, 1] over 0–255 range
    mi = row.get('mean_intensity', np.nan)
    if not np.isnan(mi):
        # Ice should be in the top fraction — anything above 200 gets full score
        scores.append((min(mi, 255) / 255.0, 0.30))

    # 2. GLCM contrast — lower is better (ice is smooth)
    #    Typical range for lunar images: 0 – 5000. Clip at 3000.
    c = row.get('contrast', np.nan)
    if not np.isnan(c):
        scores.append((1.0 - min(c, 3000) / 3000.0, 0.25))

    # 3. GLCM homogeneity — higher is better, range [0, 1]
    h = row.get('homogeneity', np.nan)
    if not np.isnan(h):
        scores.append((h, 0.20))

    # 4. GLCM energy — higher is better, range [0, 1]
    e = row.get('energy', np.nan)
    if not np.isnan(e):
        scores.append((min(e * 10, 1.0), 0.15))   # scale up — raw values are small

    # 5. LBP entropy — lower is better (less texture variety)
    #    Typical range: 0–6. Clip at 5.
    le = row.get('lbp_entropy', np.nan)
    if not np.isnan(le):
        scores.append((1.0 - min(le, 5.0) / 5.0, 0.10))

    if not scores:
        return np.nan

    total_weight = sum(w for _, w in scores)
    weighted_sum = sum(s * w for s, w in scores)
    return round(weighted_sum / total_weight, 4)


# ── Overlay generation ────────────────────────────────────────────────────────

def make_scored_overlay(gray, mask, df_regions_scored):
    """
    Colour-coded overlay:
      Green  = ice_score >= ICE_SCORE_HIGH
      Yellow = ICE_SCORE_MED <= ice_score < ICE_SCORE_HIGH
      Red    = ice_score < ICE_SCORE_MED
    """
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    overlay = rgb.copy()

    if df_regions_scored.empty:
        return overlay.astype(np.uint8)

    labeled = label(mask > 0)

    for _, row in df_regions_scored.iterrows():
        rid = int(row['region_id'])
        s   = row.get('ice_score', np.nan)
        if np.isnan(s):
            continue

        region_px = (labeled == rid)
        if not region_px.any():
            continue

        # Choose colour
        if s >= ICE_SCORE_HIGH:
            colour = np.array([0, 220, 100], dtype=np.float32)   # green
        elif s >= ICE_SCORE_MED:
            colour = np.array([255, 220, 0], dtype=np.float32)   # yellow
        else:
            colour = np.array([220, 40, 40], dtype=np.float32)   # red

        alpha = 0.55
        overlay[region_px] = (
            (1 - alpha) * rgb[region_px] + alpha * colour
        )

    return overlay.astype(np.uint8)


# ── Main ──────────────────────────────────────────────────────────────────────

def process_image(img_path: Path, mask_path: Path):
    fname = img_path.name

    img  = cv2.imread(str(img_path),  cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"  FAILED to load image: {fname}")
        return None, None
    if mask is None:
        print(f"  FAILED to load mask: {mask_path.name}")
        return None, None

    # Resize mask if needed (preprocessed vs original resolution mismatch)
    if mask.shape != img.shape:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    labeled = label(mask > 0)
    props   = regionprops(labeled, intensity_image=img)

    rows = []
    for p in props:
        if p.area < MIN_REGION_AREA:
            continue

        # Extract bounding-box patch from the grayscale image
        r0, c0, r1, c1 = p.bbox
        patch = img[r0:r1, c0:c1]

        # Only analyse the region pixels, not the full bounding box
        # (mask the patch to the region shape)
        region_mask = labeled[r0:r1, c0:c1] == p.label
        patch_masked = patch.copy()
        patch_masked[~region_mask] = int(np.mean(patch[region_mask]))

        glcm = glcm_features(patch_masked)
        lbp  = lbp_features(patch_masked)

        row = {
            'image'           : fname,
            'region_id'       : p.label,
            'bbox_minr'       : r0,
            'bbox_minc'       : c0,
            'bbox_maxr'       : r1,
            'bbox_maxc'       : c1,
            'area_px'         : p.area,
            'area_m2'         : round(p.area * GSD_METERS**2, 4),
            'centroid_row'    : round(p.centroid[0], 1),
            'centroid_col'    : round(p.centroid[1], 1),
            'mean_intensity'  : round(p.mean_intensity, 2),
            'max_intensity'   : round(p.max_intensity,  2),
            'min_intensity'   : round(p.min_intensity,  2),
            'std_intensity'   : round(float(np.std(img[labeled == p.label])), 2),
            'eccentricity'    : round(p.eccentricity, 4),
            'solidity'        : round(p.solidity, 4),
            **glcm,
            **lbp,
        }
        rows.append(row)

    if not rows:
        return pd.DataFrame(), mask

    df = pd.DataFrame(rows)

    # Compute ice score
    df['ice_score'] = df.apply(ice_confidence_score, axis=1)

    # Sort by score descending
    df = df.sort_values('ice_score', ascending=False).reset_index(drop=True)

    return df, mask


def main():
    preprocessed_path = Path(PREPROCESSED_DIR)
    masks_path        = Path(MASKS_DIR)

    image_files = sorted([
        f for f in preprocessed_path.glob("*.png")
        if f.name not in MISSED_ARTIFACTS
    ])

    if not image_files:
        print(f"ERROR: No images found in {PREPROCESSED_DIR}")
        return

    print(f"Phase 4 — Texture Analysis")
    print(f"Images to process : {len(image_files)}")
    print(f"GSD               : {GSD_METERS} m/px")
    print(f"GLCM distances    : {GLCM_DISTANCES}")
    print(f"LBP (R={LBP_RADIUS}, P={LBP_N_POINTS}, '{LBP_METHOD}')")
    print()
    print(f"  {'Image':<50} | regions | high_score | med_score | low_score")
    print("=" * 100)

    all_dfs      = []
    summary_rows = []

    for img_path in image_files:
        fname     = img_path.name
        stem      = img_path.stem
        mask_path = masks_path / (stem + "_mask.png")

        if not mask_path.exists():
            print(f"  WARNING: mask not found for {fname} — skipping")
            continue

        df, mask = process_image(img_path, mask_path)

        if df is None or df.empty:
            print(f"  {fname:<50} | no regions found")
            summary_rows.append({
                'filename'          : fname,
                'n_regions'         : 0,
                'n_high_confidence' : 0,
                'n_med_confidence'  : 0,
                'n_low_confidence'  : 0,
                'total_area_m2'     : 0,
                'high_conf_area_m2' : 0,
                'mean_ice_score'    : np.nan,
            })
            continue

        # Count by tier
        n_high = int((df['ice_score'] >= ICE_SCORE_HIGH).sum())
        n_med  = int(((df['ice_score'] >= ICE_SCORE_MED) &
                      (df['ice_score'] <  ICE_SCORE_HIGH)).sum())
        n_low  = int((df['ice_score'] <  ICE_SCORE_MED).sum())

        high_area = df.loc[df['ice_score'] >= ICE_SCORE_HIGH, 'area_m2'].sum()

        all_dfs.append(df)

        summary_rows.append({
            'filename'          : fname,
            'n_regions'         : len(df),
            'n_high_confidence' : n_high,
            'n_med_confidence'  : n_med,
            'n_low_confidence'  : n_low,
            'total_area_m2'     : round(df['area_m2'].sum(), 2),
            'high_conf_area_m2' : round(high_area, 2),
            'mean_ice_score'    : round(df['ice_score'].mean(), 4),
        })

        # ── Save scored colour mask ───────────────────────────────────────────
        img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        overlay  = make_scored_overlay(img_gray, mask, df)

        # Colour mask (just the scored regions on black background)
        scored_mask = np.zeros((*img_gray.shape, 3), dtype=np.uint8)
        labeled = label(mask > 0)
        for _, row in df.iterrows():
            rid = int(row['region_id'])
            s   = row['ice_score']
            px  = labeled == rid
            if s >= ICE_SCORE_HIGH:
                scored_mask[px] = [0, 220, 100]
            elif s >= ICE_SCORE_MED:
                scored_mask[px] = [255, 220, 0]
            else:
                scored_mask[px] = [220, 40, 40]

        cv2.imwrite(
            str(Path(OUTPUT_DIR)/'scored_masks'/(stem + '_scored.png')),
            cv2.cvtColor(scored_mask, cv2.COLOR_RGB2BGR)
        )

        # ── Save overlay figure ───────────────────────────────────────────────
        fig, axes = plt.subplots(1, 3, figsize=(20, 10))

        axes[0].imshow(img_gray, cmap='gray', vmin=0, vmax=255)
        axes[0].set_title("Preprocessed image", fontsize=11)
        axes[0].axis('off')

        axes[1].imshow(scored_mask)
        green_patch  = mpatches.Patch(color=[0, 220/255, 100/255],
                                      label=f'High (≥{ICE_SCORE_HIGH}) — {n_high} regions')
        yellow_patch = mpatches.Patch(color=[1, 220/255, 0],
                                      label=f'Medium — {n_med} regions')
        red_patch    = mpatches.Patch(color=[220/255, 40/255, 40/255],
                                      label=f'Low (<{ICE_SCORE_MED}) — {n_low} regions')
        axes[1].legend(handles=[green_patch, yellow_patch, red_patch],
                       loc='lower right', fontsize=8)
        axes[1].set_title("Scored ice candidate mask", fontsize=11)
        axes[1].axis('off')

        axes[2].imshow(overlay)
        # Annotate top-10 highest scoring regions
        top10 = df.head(10)
        for _, row in top10.iterrows():
            r0, c0 = row['bbox_minr'], row['bbox_minc']
            r1, c1 = row['bbox_maxr'], row['bbox_maxc']
            axes[2].add_patch(mpatches.Rectangle(
                (c0, r0), c1-c0, r1-r0,
                linewidth=1.2, edgecolor='white', facecolor='none'
            ))
            axes[2].text(c0, r0 - 4, f"{row['ice_score']:.2f}",
                         color='white', fontsize=6, va='bottom')
        axes[2].set_title(
            "Overlay — white boxes = top 10 by ice score",
            fontsize=11
        )
        axes[2].axis('off')

        plt.suptitle(
            f"Phase 4 — Ice Candidate Texture Scoring — {fname}\n"
            f"High={n_high}  Med={n_med}  Low={n_low} | "
            f"High-conf area = {high_area:.1f} m²",
            fontsize=12
        )
        plt.tight_layout()
        plt.savefig(
            str(Path(OUTPUT_DIR)/'overlays'/(stem + '_texture_overlay.png')),
            dpi=120, bbox_inches='tight'
        )
        plt.close()

        # ── Optional: LBP histogram plot (first image only for brevity) ───────
        if len(all_dfs) == 1 and not df.empty:
            top_region = df.iloc[0]
            img_gray_l  = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            labeled_l   = label(mask > 0)
            r0 = int(top_region['bbox_minr']); c0 = int(top_region['bbox_minc'])
            r1 = int(top_region['bbox_maxr']); c1 = int(top_region['bbox_maxc'])
            patch = img_gray_l[r0:r1, c0:c1]
            if patch.size > 0:
                lbp_img = local_binary_pattern(patch, LBP_N_POINTS, LBP_RADIUS,
                                               LBP_METHOD)
                n_bins  = LBP_N_POINTS + 2
                hist, _ = np.histogram(lbp_img.ravel(), bins=n_bins,
                                       range=(0, n_bins), density=True)
                fig2, ax2 = plt.subplots(figsize=(8, 3))
                ax2.bar(range(len(hist)), hist, color='steelblue', alpha=0.8)
                ax2.set_title(
                    f"LBP histogram — top-scored region | {fname[:40]}\n"
                    f"ice_score={top_region['ice_score']:.3f}  "
                    f"area={top_region['area_m2']:.1f} m²",
                    fontsize=10
                )
                ax2.set_xlabel("LBP pattern bin")
                ax2.set_ylabel("Normalised frequency")
                ax2.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(
                    str(Path(OUTPUT_DIR)/'lbp_hists'/(stem + '_lbp_hist.png')),
                    dpi=120, bbox_inches='tight'
                )
                plt.close()

        print(
            f"  {fname:<50} | {len(df):7d} | "
            f"{n_high:10d} | {n_med:9d} | {n_low:9d}"
        )

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv(
            Path(OUTPUT_DIR)/'reports'/'texture_features.csv', index=False
        )

        # Scored regions: only keep high + medium confidence for Phase 5
        df_scored = df_all[df_all['ice_score'] >= ICE_SCORE_MED].copy()
        df_scored.to_csv(
            Path(OUTPUT_DIR)/'reports'/'scored_regions.csv', index=False
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(
        Path(OUTPUT_DIR)/'reports'/'phase4_summary.csv', index=False
    )

    # ── Print summary ─────────────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("PHASE 4 COMPLETE")
    print("=" * 100)
    print(f"  Images processed           : {len(summary_rows)}")
    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        print(f"  Total regions analysed     : {len(df_all):,}")
        n_high_total = (df_all['ice_score'] >= ICE_SCORE_HIGH).sum()
        n_med_total  = ((df_all['ice_score'] >= ICE_SCORE_MED) &
                        (df_all['ice_score'] <  ICE_SCORE_HIGH)).sum()
        print(f"  High confidence (≥{ICE_SCORE_HIGH})   : {n_high_total:,}")
        print(f"  Medium confidence (≥{ICE_SCORE_MED})  : {n_med_total:,}")
        print(f"  Mean ice score (all)       : {df_all['ice_score'].mean():.4f}")
        print()
        print("  Outputs:")
        print(f"    Scored masks    → {Path(OUTPUT_DIR)/'scored_masks'}")
        print(f"    Overlay figs    → {Path(OUTPUT_DIR)/'overlays'}")
        print(f"    Texture CSV     → {Path(OUTPUT_DIR)/'reports'/'texture_features.csv'}")
        print(f"    Scored regions  → {Path(OUTPUT_DIR)/'reports'/'scored_regions.csv'}")
        print(f"    Summary CSV     → {Path(OUTPUT_DIR)/'reports'/'phase4_summary.csv'}")
        print()
        print("  TARGET CHECK:")
        if n_high_total == 0:
            print("  ✗ No high-confidence regions — consider lowering ICE_SCORE_HIGH to 0.55")
        elif n_high_total > 5000:
            print("  ✗ Too many high-confidence regions — consider raising ICE_SCORE_HIGH to 0.70")
        else:
            print(f"  ✓ {n_high_total} high-confidence regions — inspect overlays visually")
        print()
        print("  NEXT STEP → Phase 5: spatial analysis + final report")
        print("  Use scored_regions.csv as input.")
        print("  Focus analysis on high-confidence (green) regions.")


if __name__ == "__main__":
    main()
