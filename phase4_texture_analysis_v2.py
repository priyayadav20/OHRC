"""
Phase 4 — Texture Analysis for Ice Candidate Validation  (v2)
===============================================================
WHY v1 FAILED
─────────────
The percentile threshold (p=95) guarantees every retained region is already
in the top 5% of intensity. So using mean_intensity as a scoring component
always returns ~1.0 for every region → mean score = 0.89 → everything "high".

FIX: Relative / comparative scoring
─────────────────────────────────────
Instead of scoring each region in isolation, we compare each candidate region
against the *surrounding background* in the same image. A true ice candidate
will be:
  • Brighter than its local neighbourhood (intensity contrast vs background)
  • More compact / convex (solidity, eccentricity)
  • More spatially uniform inside (low internal std_intensity)
  • Texturally smoother inside than outside (GLCM contrast inside < outside)

This produces genuine spread in scores because all signals are relative,
even though every region is already bright by construction.

Scoring components (all relative, range 0–1):
  1. Local brightness excess        weight 0.30
     — how much brighter is the region vs its 5-px dilated border?
  2. Internal uniformity            weight 0.25
     — low std_intensity relative to the image's background std
  3. Compactness (solidity)         weight 0.20
     — ice patches tend to be blob-like, not spidery
  4. GLCM contrast ratio            weight 0.15
     — contrast inside region / contrast of background patch
  5. Size bonus                     weight 0.10
     — larger compact regions are more likely real deposits

Output:
  phase4_texture_v2/
  ├── scored_masks/
  ├── overlays/
  ├── diagnostics/     ← score distribution histograms
  └── reports/
      ├── texture_features_v2.csv
      ├── scored_regions_v2.csv     ← top-tier only (for Phase 5)
      └── phase4_summary_v2.csv

Run:
    python phase4_texture_analysis_v2.py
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
from skimage.feature import graycomatrix, graycoprops
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ─────────────────────────────────────────────────────────────────────
PREPROCESSED_DIR = r"D:\Projects\OHRC\preprocessed_v2\clean"
MASKS_DIR        = r"D:\Projects\OHRC\thresholding_v2\masks"
ORIGINAL_DIR     = r"D:\Projects\OHRC\dataset"
OUTPUT_DIR       = r"D:\Projects\OHRC\phase4_texture_v2"

GSD_METERS       = 0.25
MIN_REGION_AREA  = 50        # pixels — same as Phase 3

# GLCM
GLCM_DISTANCES   = [1, 2, 3]
GLCM_ANGLES      = [0, np.pi/4, np.pi/2, 3*np.pi/4]

# Score tier thresholds — applied AFTER computing the full distribution
# These are percentile cutoffs of the score distribution itself,
# so they always produce a meaningful split regardless of absolute values.
# Top 20% → High, next 30% → Medium, bottom 50% → Low
HIGH_SCORE_PERCENTILE = 80   # top 20% of scores = "High confidence"
MED_SCORE_PERCENTILE  = 50   # next 30% = "Medium"

# Border dilation for local background measurement
BORDER_DILATION_PX = 5

# Missed artifact — skip (same as Phase 3)
MISSED_ARTIFACTS = {
    "ch2_ohr_ncp_20240229T0134448062_b_brw_d18.png",
}
# ──────────────────────────────────────────────────────────────────────────────

for sub in ['scored_masks', 'overlays', 'diagnostics', 'reports']:
    Path(OUTPUT_DIR, sub).mkdir(parents=True, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def glcm_contrast(patch: np.ndarray) -> float:
    """Mean GLCM contrast (averaged over distances and angles). Lower = smoother."""
    if patch.size < 16:
        return np.nan
    patch_q = (patch // 4).astype(np.uint8)  # quantise to 64 levels
    try:
        glcm = graycomatrix(patch_q, distances=GLCM_DISTANCES,
                            angles=GLCM_ANGLES, levels=64,
                            symmetric=True, normed=True)
        return float(np.mean(graycoprops(glcm, 'contrast')))
    except Exception:
        return np.nan


def border_background(img: np.ndarray, region_mask_bool: np.ndarray,
                      dilation_px: int = BORDER_DILATION_PX):
    """
    Extract pixels just outside the region (the local background ring).
    Returns the background pixel values as a 1D array.
    """
    region_u8 = region_mask_bool.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)
    )
    dilated   = cv2.dilate(region_u8, kernel)
    border_px = (dilated > 0) & (~region_mask_bool)
    vals      = img[border_px]
    return vals if vals.size > 0 else None


def safe_norm(value, low, high):
    """Normalise value to [0,1] given expected [low, high] range. Clips."""
    if high == low:
        return 0.5
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


# ── Per-image processing ──────────────────────────────────────────────────────

def process_image(img: np.ndarray, mask: np.ndarray, fname: str):
    """
    Compute relative texture features and ice scores for all regions in one image.
    Returns a DataFrame with one row per region.
    """
    labeled = label(mask > 0)
    props   = regionprops(labeled, intensity_image=img)

    # Image-level background statistics (pixels NOT in any candidate region)
    background_px = img[mask == 0].astype(np.float32)
    bg_mean = float(np.mean(background_px)) if background_px.size > 0 else 128.0
    bg_std  = float(np.std(background_px))  if background_px.size > 0 else 30.0

    rows = []

    for p in props:
        if p.area < MIN_REGION_AREA:
            continue

        r0, c0, r1, c1 = p.bbox
        region_bool = (labeled[r0:r1, c0:c1] == p.label)
        img_patch   = img[r0:r1, c0:c1]

        # ── Internal stats ────────────────────────────────────────────────────
        region_pixels   = img[labeled == p.label].astype(np.float32)
        region_mean     = float(np.mean(region_pixels))
        region_std      = float(np.std(region_pixels))

        # ── Local background ring ─────────────────────────────────────────────
        bg_vals = border_background(img, labeled == p.label)
        local_bg_mean = float(np.mean(bg_vals)) if bg_vals is not None else bg_mean
        local_bg_std  = float(np.std(bg_vals))  if bg_vals is not None else bg_std

        # ── GLCM contrast: inside vs background patch ─────────────────────────
        # Inside: use masked patch
        inside_patch = img_patch.copy()
        inside_patch[~region_bool] = int(region_mean)
        glcm_inside = glcm_contrast(inside_patch)

        # Background patch at same location (dilated border)
        bg_mask_full = np.zeros(img.shape, dtype=bool)
        region_u8    = (labeled == p.label).astype(np.uint8) * 255
        kernel       = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * BORDER_DILATION_PX + 1, 2 * BORDER_DILATION_PX + 1)
        )
        dilated  = cv2.dilate(region_u8, kernel)
        bg_mask_full = (dilated > 0) & (labeled == 0)
        bg_patch_full = img.copy()
        bg_patch_full[~bg_mask_full] = int(local_bg_mean)
        # crop to bounding box + border
        pad = BORDER_DILATION_PX
        r0p = max(0, r0 - pad); r1p = min(img.shape[0], r1 + pad)
        c0p = max(0, c0 - pad); c1p = min(img.shape[1], c1 + pad)
        glcm_outside = glcm_contrast(bg_patch_full[r0p:r1p, c0p:c1p])

        rows.append({
            'image'           : fname,
            'region_id'       : p.label,
            'area_px'         : p.area,
            'area_m2'         : round(p.area * GSD_METERS**2, 4),
            'centroid_row'    : round(p.centroid[0], 1),
            'centroid_col'    : round(p.centroid[1], 1),
            'bbox_minr'       : r0,
            'bbox_minc'       : c0,
            'bbox_maxr'       : r1,
            'bbox_maxc'       : c1,

            # Absolute intensity
            'region_mean'     : round(region_mean, 2),
            'region_std'      : round(region_std,  2),
            'local_bg_mean'   : round(local_bg_mean, 2),
            'local_bg_std'    : round(local_bg_std,  2),
            'global_bg_mean'  : round(bg_mean, 2),
            'global_bg_std'   : round(bg_std,  2),

            # Relative signals (the real discriminators)
            'brightness_excess'  : round(region_mean - local_bg_mean, 2),
            'uniformity_ratio'   : round(region_std / (local_bg_std + 1e-6), 4),
            'glcm_contrast_inside'  : round(glcm_inside,   4) if not np.isnan(glcm_inside)  else np.nan,
            'glcm_contrast_outside' : round(glcm_outside,  4) if not np.isnan(glcm_outside) else np.nan,
            'glcm_contrast_ratio'   : round(glcm_inside / (glcm_outside + 1e-6), 4)
                                      if (not np.isnan(glcm_inside) and not np.isnan(glcm_outside))
                                      else np.nan,

            # Shape
            'solidity'        : round(p.solidity,     4),
            'eccentricity'    : round(p.eccentricity, 4),
        })

    return pd.DataFrame(rows)


def compute_ice_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ice confidence score using relative features.
    All components are normalised to [0,1] using the dataset-wide distribution
    so no signal can dominate by accident.

    Component               Weight  Direction
    brightness_excess        0.30   higher → more ice-like
    uniformity_ratio         0.25   lower  → more ice-like (smooth inside)
    glcm_contrast_ratio      0.20   lower  → smoother inside than background
    solidity                 0.15   higher → more compact
    log(area_px)             0.10   larger → more plausible (size bonus)
    """
    df = df.copy()

    # 1. Brightness excess  — normalise across dataset
    be = df['brightness_excess'].values
    be_low, be_high = np.nanpercentile(be, 5), np.nanpercentile(be, 95)
    df['score_brightness'] = [safe_norm(v, be_low, be_high) for v in be]

    # 2. Uniformity ratio (region_std / local_bg_std) — lower is better
    ur = df['uniformity_ratio'].values
    ur_low, ur_high = np.nanpercentile(ur, 5), np.nanpercentile(ur, 95)
    df['score_uniformity'] = [1.0 - safe_norm(v, ur_low, ur_high) for v in ur]

    # 3. GLCM contrast ratio — lower is better (smooth inside vs rough outside)
    cr = df['glcm_contrast_ratio'].fillna(1.0).values
    cr_low, cr_high = np.nanpercentile(cr, 5), np.nanpercentile(cr, 95)
    df['score_glcm'] = [1.0 - safe_norm(v, cr_low, cr_high) for v in cr]

    # 4. Solidity — higher is better
    sol = df['solidity'].values
    sol_low, sol_high = np.nanpercentile(sol, 5), np.nanpercentile(sol, 95)
    df['score_solidity'] = [safe_norm(v, sol_low, sol_high) for v in sol]

    # 5. Log area — larger is more interesting
    log_area = np.log1p(df['area_px'].values)
    la_low, la_high = np.nanpercentile(log_area, 5), np.nanpercentile(log_area, 95)
    df['score_size'] = [safe_norm(v, la_low, la_high) for v in log_area]

    # Weighted sum
    df['ice_score'] = (
        0.30 * df['score_brightness'] +
        0.25 * df['score_uniformity'] +
        0.20 * df['score_glcm']       +
        0.15 * df['score_solidity']   +
        0.10 * df['score_size']
    ).round(4)

    return df


def assign_tiers(df: pd.DataFrame):
    """
    Assign score tiers based on percentile cutoffs of the actual score
    distribution — so we always get a meaningful 3-way split.
    """
    scores = df['ice_score'].values
    high_thresh = np.nanpercentile(scores, HIGH_SCORE_PERCENTILE)
    med_thresh  = np.nanpercentile(scores, MED_SCORE_PERCENTILE)

    def tier(s):
        if s >= high_thresh: return 'HIGH'
        if s >= med_thresh:  return 'MED'
        return 'LOW'

    df = df.copy()
    df['tier'] = df['ice_score'].apply(tier)
    return df, high_thresh, med_thresh


# ── Overlay ───────────────────────────────────────────────────────────────────

def make_scored_overlay(gray, mask, df_scored, labeled):
    rgb     = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    overlay = rgb.copy()
    COLOURS = {
        'HIGH' : np.array([0,   220, 100], dtype=np.float32),
        'MED'  : np.array([255, 210,   0], dtype=np.float32),
        'LOW'  : np.array([220,  40,  40], dtype=np.float32),
    }
    alpha = 0.55
    for _, row in df_scored.iterrows():
        rid    = int(row['region_id'])
        colour = COLOURS.get(row['tier'], COLOURS['LOW'])
        px     = labeled == rid
        overlay[px] = (1 - alpha) * rgb[px] + alpha * colour
    return overlay.astype(np.uint8)


# ── Main ──────────────────────────────────────────────────────────────────────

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

    print("Phase 4 — Texture Analysis v2 (Relative Scoring)")
    print(f"Images to process  : {len(image_files)}")
    print(f"Score tiers        : top {100-HIGH_SCORE_PERCENTILE}% = HIGH  |  "
          f"next {HIGH_SCORE_PERCENTILE-MED_SCORE_PERCENTILE}% = MED  |  "
          f"bottom {MED_SCORE_PERCENTILE}% = LOW")
    print()

    # ── Pass 1: collect all features across all images ────────────────────────
    print("Pass 1/2 — computing features...")
    per_image_data = {}   # fname → (img, mask, labeled, df_features)

    for img_path in image_files:
        fname     = img_path.name
        stem      = img_path.stem
        mask_path = masks_path / (stem + "_mask.png")

        if not mask_path.exists():
            print(f"  WARNING: mask not found for {fname} — skipping")
            continue

        img  = cv2.imread(str(img_path),  cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            print(f"  FAILED to load: {fname}")
            continue

        if mask.shape != img.shape:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        df = process_image(img, mask, fname)
        labeled = label(mask > 0)
        per_image_data[fname] = (img, mask, labeled, df)
        print(f"  {fname[:52]:<52} | {len(df):5d} regions extracted")

    if not per_image_data:
        print("ERROR: No data to process.")
        return

    # ── Pass 2: score across full dataset distribution ────────────────────────
    print()
    print("Pass 2/2 — computing scores across full dataset distribution...")

    all_features = pd.concat(
        [data[3] for data in per_image_data.values()],
        ignore_index=True
    )

    if all_features.empty:
        print("ERROR: No regions found. Check mask paths.")
        return

    all_scored = compute_ice_scores(all_features)
    all_tiered, high_thresh, med_thresh = assign_tiers(all_scored)

    print(f"  Score range        : {all_tiered['ice_score'].min():.4f} – "
          f"{all_tiered['ice_score'].max():.4f}")
    print(f"  Mean / Std         : {all_tiered['ice_score'].mean():.4f} / "
          f"{all_tiered['ice_score'].std():.4f}")
    print(f"  HIGH threshold     : ≥ {high_thresh:.4f}")
    print(f"  MED  threshold     : ≥ {med_thresh:.4f}")
    print()

    # ── Save score distribution plot ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(all_tiered['ice_score'], bins=50, color='steelblue', alpha=0.8)
    ax.axvline(high_thresh, color='green',  lw=2, linestyle='--',
               label=f'HIGH threshold ({high_thresh:.3f})')
    ax.axvline(med_thresh,  color='orange', lw=2, linestyle='--',
               label=f'MED threshold ({med_thresh:.3f})')
    ax.set_xlabel('Ice confidence score', fontsize=11)
    ax.set_ylabel('Region count', fontsize=11)
    ax.set_title('Phase 4 — Ice score distribution (all images combined)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(Path(OUTPUT_DIR)/'diagnostics'/'score_distribution.png'),
                dpi=130, bbox_inches='tight')
    plt.close()

    # ── Generate per-image outputs ────────────────────────────────────────────
    print(f"  {'Image':<52} | HIGH | MED  | LOW  | high_area_m²")
    print("=" * 95)

    summary_rows = []

    for fname, (img, mask, labeled, _) in per_image_data.items():
        stem   = Path(fname).stem
        df_img = all_tiered[all_tiered['image'] == fname].copy()

        if df_img.empty:
            continue

        n_high = int((df_img['tier'] == 'HIGH').sum())
        n_med  = int((df_img['tier'] == 'MED').sum())
        n_low  = int((df_img['tier'] == 'LOW').sum())
        high_area = df_img.loc[df_img['tier'] == 'HIGH', 'area_m2'].sum()

        summary_rows.append({
            'filename'          : fname,
            'n_regions'         : len(df_img),
            'n_high'            : n_high,
            'n_med'             : n_med,
            'n_low'             : n_low,
            'high_conf_area_m2' : round(high_area, 2),
            'total_area_m2'     : round(df_img['area_m2'].sum(), 2),
            'mean_ice_score'    : round(df_img['ice_score'].mean(), 4),
            'max_ice_score'     : round(df_img['ice_score'].max(), 4),
        })

        # Scored colour mask
        COLOURS_BGR = {
            'HIGH' : (100, 220,   0),   # green  in BGR
            'MED'  : (  0, 210, 255),   # yellow
            'LOW'  : ( 40,  40, 220),   # red
        }
        scored_mask = np.zeros((*img.shape, 3), dtype=np.uint8)
        for _, row in df_img.iterrows():
            px = labeled == int(row['region_id'])
            scored_mask[px] = COLOURS_BGR[row['tier']]
        cv2.imwrite(
            str(Path(OUTPUT_DIR)/'scored_masks'/(stem + '_scored.png')),
            scored_mask
        )

        # Overlay figure
        overlay = make_scored_overlay(img, mask, df_img, labeled)
        fig, axes = plt.subplots(1, 3, figsize=(21, 10))

        axes[0].imshow(img, cmap='gray', vmin=0, vmax=255)
        axes[0].set_title("Preprocessed image", fontsize=11)
        axes[0].axis('off')

        axes[1].imshow(cv2.cvtColor(scored_mask, cv2.COLOR_BGR2RGB))
        axes[1].set_title(
            f"Scored ice candidates\n"
            f"GREEN={n_high} HIGH  |  YELLOW={n_med} MED  |  RED={n_low} LOW",
            fontsize=10
        )
        axes[1].axis('off')

        axes[2].imshow(overlay)
        top10 = df_img[df_img['tier'] == 'HIGH'].nlargest(10, 'ice_score')
        for _, row in top10.iterrows():
            r0, c0 = row['bbox_minr'], row['bbox_minc']
            r1, c1 = row['bbox_maxr'], row['bbox_maxc']
            axes[2].add_patch(mpatches.Rectangle(
                (c0, r0), c1-c0, r1-r0,
                lw=1.2, edgecolor='white', facecolor='none'
            ))
            axes[2].text(c0, r0 - 3, f"{row['ice_score']:.3f}",
                         color='white', fontsize=5.5, va='bottom')
        axes[2].set_title(
            f"Overlay — white boxes = top-10 HIGH by score\n"
            f"High-confidence area = {high_area:.1f} m²",
            fontsize=10
        )
        axes[2].axis('off')

        plt.suptitle(
            f"Phase 4 Texture Scoring (relative) — {fname}",
            fontsize=12
        )
        plt.tight_layout()
        plt.savefig(
            str(Path(OUTPUT_DIR)/'overlays'/(stem + '_texture_overlay.png')),
            dpi=120, bbox_inches='tight'
        )
        plt.close()

        print(
            f"  {fname:<52} | {n_high:4d} | {n_med:4d} | {n_low:4d} | {high_area:8.1f}"
        )

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    all_tiered.to_csv(
        Path(OUTPUT_DIR)/'reports'/'texture_features_v2.csv', index=False
    )
    scored_top = all_tiered[all_tiered['tier'].isin(['HIGH', 'MED'])].copy()
    scored_top.to_csv(
        Path(OUTPUT_DIR)/'reports'/'scored_regions_v2.csv', index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        Path(OUTPUT_DIR)/'reports'/'phase4_summary_v2.csv', index=False
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    n_high_total = int((all_tiered['tier'] == 'HIGH').sum())
    n_med_total  = int((all_tiered['tier'] == 'MED').sum())
    n_low_total  = int((all_tiered['tier'] == 'LOW').sum())

    print()
    print("=" * 95)
    print("PHASE 4 v2 COMPLETE")
    print("=" * 95)
    print(f"  Total regions           : {len(all_tiered):,}")
    print(f"  HIGH confidence (top {100-HIGH_SCORE_PERCENTILE}%) : {n_high_total:,}")
    print(f"  MED  confidence         : {n_med_total:,}")
    print(f"  LOW  (filtered out)     : {n_low_total:,}")
    print(f"  Score range             : {all_tiered['ice_score'].min():.4f} – "
          f"{all_tiered['ice_score'].max():.4f}  (mean {all_tiered['ice_score'].mean():.4f})")
    print()
    print("  Outputs:")
    print(f"    Score dist plot  → {Path(OUTPUT_DIR)/'diagnostics'/'score_distribution.png'}")
    print(f"    Scored masks     → {Path(OUTPUT_DIR)/'scored_masks'}")
    print(f"    Overlay figs     → {Path(OUTPUT_DIR)/'overlays'}")
    print(f"    All features     → {Path(OUTPUT_DIR)/'reports'/'texture_features_v2.csv'}")
    print(f"    HIGH+MED regions → {Path(OUTPUT_DIR)/'reports'/'scored_regions_v2.csv'}")
    print(f"    Summary          → {Path(OUTPUT_DIR)/'reports'/'phase4_summary_v2.csv'}")
    print()
    print("  NEXT STEP → phase5_spatial_analysis.py")
    print("  Input: scored_regions_v2.csv  (HIGH + MED tier regions only)")
    print("  Focus:  HIGH tier regions — spatially cluster them and map")
    print("          their distribution relative to crater geometry.")


if __name__ == "__main__":
    main()
