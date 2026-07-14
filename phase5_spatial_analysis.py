"""
Phase 5 — Spatial Analysis & Final Report
==========================================
Input : phase4_texture_v2/reports/scored_regions_v2.csv
        phase4_texture_v2/reports/phase4_summary_v2.csv
        phase4_texture_v2/overlays/ (for reference figures)

What this phase does:
  1. Cluster HIGH-tier regions per image using DBSCAN (density-based) to find
     spatially coherent ice deposits (clusters > isolated noise pixels).
  2. Compute per-cluster statistics: area, centroid, mean ice score,
     spatial extent.
  3. Produce a final summary map per image: original + cluster overlay with
     cluster IDs and areas annotated.
  4. Generate a cross-image summary: which images have the most / largest
     ice candidate clusters? Are certain dates or orbit parameters associated
     with more detections?
  5. Write a clean final report CSV for your assignment submission.

Output:
  phase5_spatial/
  ├── cluster_maps/     ← final annotated maps per image
  ├── reports/
  │   ├── clusters.csv             ← per-cluster statistics
  │   ├── cross_image_summary.csv  ← one row per image
  │   └── final_report.csv         ← clean assignment-ready table
  └── diagnostics/
      ├── cluster_size_distribution.png
      └── detections_per_image.png

Run:
    python phase5_spatial_analysis.py
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from pathlib import Path
from sklearn.cluster import DBSCAN
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ─────────────────────────────────────────────────────────────────────
SCORED_REGIONS_CSV  = r"D:\Projects\OHRC\phase4_texture_v2\reports\scored_regions_v2.csv"
PHASE4_SUMMARY_CSV  = r"D:\Projects\OHRC\phase4_texture_v2\reports\phase4_summary_v2.csv"
PREPROCESSED_DIR    = r"D:\Projects\OHRC\preprocessed_v2\clean"
SCORED_MASKS_DIR    = r"D:\Projects\OHRC\phase4_texture_v2\scored_masks"
OUTPUT_DIR          = r"D:\Projects\OHRC\phase5_spatial"

GSD_METERS          = 0.25

# DBSCAN clustering parameters
# eps = max distance (in pixels) between two regions to be in the same cluster
# Think of it as: craters / ice patches within this radius belong to one deposit.
DBSCAN_EPS          = 80    # pixels ≈ 20 m at 0.25 m/px — tune if needed
DBSCAN_MIN_SAMPLES  = 2     # minimum regions to form a cluster (not noise)

# Only cluster HIGH-tier regions. MED regions are shown separately.
TIER_FOR_CLUSTERING = 'HIGH'

# Minimum cluster area to report (too-small clusters = noise)
MIN_CLUSTER_AREA_M2 = 5.0   # m²
# ──────────────────────────────────────────────────────────────────────────────

for sub in ['cluster_maps', 'reports', 'diagnostics']:
    Path(OUTPUT_DIR, sub).mkdir(parents=True, exist_ok=True)


# ── Load Phase 4 outputs ──────────────────────────────────────────────────────

def load_data():
    df_scored  = pd.read_csv(SCORED_REGIONS_CSV)
    df_summary = pd.read_csv(PHASE4_SUMMARY_CSV)
    print(f"Loaded {len(df_scored):,} scored regions from Phase 4")
    print(f"  HIGH tier : {(df_scored['tier']=='HIGH').sum():,}")
    print(f"  MED  tier : {(df_scored['tier']=='MED').sum():,}")
    return df_scored, df_summary


# ── DBSCAN clustering ─────────────────────────────────────────────────────────

def cluster_image_regions(df_img: pd.DataFrame):
    """
    Run DBSCAN on centroid coordinates of HIGH-tier regions.
    Returns the DataFrame with a 'cluster_id' column added.
    cluster_id = -1 means noise (isolated region, not part of any cluster).
    """
    high = df_img[df_img['tier'] == TIER_FOR_CLUSTERING].copy()
    if len(high) < DBSCAN_MIN_SAMPLES:
        high['cluster_id'] = -1
        return high

    coords = high[['centroid_row', 'centroid_col']].values
    db     = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit(coords)
    high['cluster_id'] = db.labels_
    return high


def cluster_stats(df_clustered: pd.DataFrame, fname: str):
    """Compute statistics for each cluster."""
    rows = []
    for cid in sorted(df_clustered['cluster_id'].unique()):
        sub = df_clustered[df_clustered['cluster_id'] == cid]
        total_area = sub['area_m2'].sum()
        if cid == -1:
            label_str = 'noise'
        else:
            label_str = f'C{cid:03d}'
        rows.append({
            'image'              : fname,
            'cluster_id'         : cid,
            'cluster_label'      : label_str,
            'n_regions'          : len(sub),
            'total_area_m2'      : round(total_area, 3),
            'centroid_row'       : round(sub['centroid_row'].mean(), 1),
            'centroid_col'       : round(sub['centroid_col'].mean(), 1),
            'mean_ice_score'     : round(sub['ice_score'].mean(), 4),
            'max_ice_score'      : round(sub['ice_score'].max(), 4),
            'mean_brightness_excess' : round(sub['brightness_excess'].mean(), 2),
            'spatial_extent_px'  : round(
                max(sub['centroid_row'].max() - sub['centroid_row'].min(),
                    sub['centroid_col'].max() - sub['centroid_col'].min()), 1
            ) if len(sub) > 1 else 0.0,
            'is_noise'           : (cid == -1),
        })
    return pd.DataFrame(rows)


# ── Cluster map figure ────────────────────────────────────────────────────────

def make_cluster_map(fname, df_high_clustered, df_med, img, scored_mask_bgr):
    """
    3-panel figure:
      Left   — original preprocessed image
      Centre — Phase 4 scored mask (green/yellow/red) for context
      Right  — DBSCAN cluster overlay: each cluster in a distinct colour,
               noise in grey, MED regions in yellow outline
    """
    h, w = img.shape

    # Build cluster overlay on the original image
    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(np.float32)

    # Assign a colour per cluster (skip -1 = noise)
    cluster_ids = sorted([c for c in df_high_clustered['cluster_id'].unique()
                          if c >= 0])
    cmap = cm.get_cmap('tab20', max(len(cluster_ids), 1))

    # Draw MED regions as thin yellow dots
    for _, row in df_med.iterrows():
        cr, cc = int(row['centroid_row']), int(row['centroid_col'])
        if 0 <= cr < h and 0 <= cc < w:
            cv2.circle(overlay, (cc, cr), 4, (255, 220, 0), 1)

    # Draw HIGH noise regions as grey dots
    noise = df_high_clustered[df_high_clustered['cluster_id'] == -1]
    for _, row in noise.iterrows():
        cr, cc = int(row['centroid_row']), int(row['centroid_col'])
        if 0 <= cr < h and 0 <= cc < w:
            cv2.circle(overlay, (cc, cr), 5, (160, 160, 160), -1)

    # Draw clustered HIGH regions — colour by cluster, size by area
    legend_patches = []
    for i, cid in enumerate(cluster_ids):
        colour_f = np.array(cmap(i)[:3]) * 255
        colour_i = tuple(int(c) for c in colour_f)
        sub = df_high_clustered[df_high_clustered['cluster_id'] == cid]

        for _, row in sub.iterrows():
            cr, cc = int(row['centroid_row']), int(row['centroid_col'])
            radius  = max(5, int(np.sqrt(row['area_px']) // 2))
            if 0 <= cr < h and 0 <= cc < w:
                cv2.circle(overlay, (cc, cr), radius, colour_i, -1)

        # Cluster centroid label
        cen_r = int(sub['centroid_row'].mean())
        cen_c = int(sub['centroid_col'].mean())
        label_text = f"C{cid:02d} ({sub['area_m2'].sum():.0f}m²)"
        cv2.putText(overlay, label_text, (max(0, cen_c - 20), max(12, cen_r - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)

        legend_patches.append(
            mpatches.Patch(
                color=cmap(i),
                label=f"C{cid:02d} — {len(sub)} regions, {sub['area_m2'].sum():.1f} m²"
            )
        )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(21, 10))

    axes[0].imshow(img, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title("Preprocessed image", fontsize=11)
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(scored_mask_bgr, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Phase 4 scored mask\n(GREEN=HIGH, YELLOW=MED, RED=LOW)",
                      fontsize=10)
    axes[1].axis('off')

    axes[2].imshow(overlay)
    if legend_patches:
        axes[2].legend(handles=legend_patches, loc='lower right',
                       fontsize=7, framealpha=0.7)
    # Add noise/MED legend items manually
    axes[2].scatter([], [], c='grey',             s=30, label=f'HIGH noise ({len(noise)})')
    axes[2].scatter([], [], c='yellow', marker='o', s=20, label=f'MED regions ({len(df_med)})')
    axes[2].set_title(
        f"DBSCAN clusters (eps={DBSCAN_EPS}px, min={DBSCAN_MIN_SAMPLES})\n"
        f"{len(cluster_ids)} clusters found",
        fontsize=10
    )
    axes[2].axis('off')

    plt.suptitle(f"Phase 5 — Spatial Cluster Analysis — {fname}", fontsize=12)
    plt.tight_layout()
    return fig


# ── Cross-image summary chart ─────────────────────────────────────────────────

def make_summary_charts(df_cross):
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    labels = df_cross['date_label']

    axes[0].bar(labels, df_cross['n_clusters'], color='steelblue', alpha=0.85)
    axes[0].set_title("Number of ice candidate clusters", fontsize=11)
    axes[0].set_ylabel("Cluster count")
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].bar(labels, df_cross['total_cluster_area_m2'],
                color='seagreen', alpha=0.85)
    axes[1].set_title("Total clustered ice candidate area (m²)", fontsize=11)
    axes[1].set_ylabel("m²")
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(axis='y', alpha=0.3)

    axes[2].bar(labels, df_cross['mean_ice_score'],
                color='darkorange', alpha=0.85)
    axes[2].set_title("Mean ice score (HIGH tier regions)", fontsize=11)
    axes[2].set_ylabel("Score")
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(axis='y', alpha=0.3)

    plt.suptitle("Phase 5 — Cross-image ice candidate summary", fontsize=13)
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    df_scored, df_p4_summary = load_data()

    all_cluster_rows  = []
    cross_image_rows  = []
    processed_images  = []

    images = df_scored['image'].unique()
    print(f"\nRunning DBSCAN clustering on {len(images)} images...")
    print(f"  {'Image':<52} | clusters | HIGH regions | noise | total_area_m²")
    print("=" * 100)

    for fname in sorted(images):
        stem = Path(fname).stem
        df_img_all = df_scored[df_scored['image'] == fname].copy()
        df_med     = df_img_all[df_img_all['tier'] == 'MED'].copy()

        # Cluster HIGH-tier regions
        df_high_clustered = cluster_image_regions(df_img_all)
        stats_df = cluster_stats(df_high_clustered, fname)

        # Filter out noise and tiny clusters for reporting
        real_clusters = stats_df[
            (~stats_df['is_noise']) &
            (stats_df['total_area_m2'] >= MIN_CLUSTER_AREA_M2)
        ]
        n_clusters   = len(real_clusters)
        noise_count  = int((df_high_clustered['cluster_id'] == -1).sum())
        total_area   = real_clusters['total_area_m2'].sum()
        mean_score   = df_high_clustered['ice_score'].mean() if len(df_high_clustered) > 0 else 0

        all_cluster_rows.append(stats_df)

        # Date label from filename (chars 8-16: YYYYMMDD)
        date_label = fname[8:16] if len(fname) > 16 else fname[:8]

        cross_image_rows.append({
            'filename'             : fname,
            'date_label'           : date_label,
            'n_high_regions'       : len(df_high_clustered),
            'n_med_regions'        : len(df_med),
            'n_clusters'           : n_clusters,
            'n_noise_regions'      : noise_count,
            'total_cluster_area_m2': round(total_area, 2),
            'largest_cluster_m2'   : round(real_clusters['total_area_m2'].max(), 2)
                                     if not real_clusters.empty else 0,
            'mean_ice_score'       : round(mean_score, 4),
        })

        # Load image + scored mask for figure
        img_path  = Path(PREPROCESSED_DIR) / fname
        mask_path = Path(SCORED_MASKS_DIR) / (stem + '_scored.png')

        img         = cv2.imread(str(img_path),  cv2.IMREAD_GRAYSCALE)
        scored_mask = cv2.imread(str(mask_path))   # BGR

        if img is None:
            print(f"  WARNING: Could not load image {fname} for figure — skipping figure")
        else:
            if scored_mask is None:
                scored_mask = np.zeros((*img.shape, 3), dtype=np.uint8)

            fig = make_cluster_map(fname, df_high_clustered, df_med, img, scored_mask)
            fig.savefig(
                str(Path(OUTPUT_DIR)/'cluster_maps'/(stem + '_clusters.png')),
                dpi=120, bbox_inches='tight'
            )
            plt.close(fig)

        processed_images.append(fname)
        print(f"  {fname:<52} | {n_clusters:8d} | {len(df_high_clustered):12d} | "
              f"{noise_count:5d} | {total_area:10.1f}")

    # ── Save cluster CSVs ─────────────────────────────────────────────────────
    if all_cluster_rows:
        df_all_clusters = pd.concat(all_cluster_rows, ignore_index=True)
        df_all_clusters.to_csv(
            Path(OUTPUT_DIR)/'reports'/'clusters.csv', index=False
        )

    df_cross = pd.DataFrame(cross_image_rows)
    df_cross.to_csv(
        Path(OUTPUT_DIR)/'reports'/'cross_image_summary.csv', index=False
    )

    # ── Final report (clean, assignment-ready) ────────────────────────────────
    final_cols = [
        'date_label', 'n_high_regions', 'n_clusters',
        'total_cluster_area_m2', 'largest_cluster_m2', 'mean_ice_score'
    ]
    df_final = df_cross[final_cols].copy()
    df_final.columns = [
        'Acquisition Date', 'HIGH Candidate Regions',
        'Ice Deposit Clusters', 'Total Candidate Area (m²)',
        'Largest Cluster (m²)', 'Mean Ice Score'
    ]
    df_final.to_csv(
        Path(OUTPUT_DIR)/'reports'/'final_report.csv', index=False
    )

    # ── Summary charts ────────────────────────────────────────────────────────
    fig_chart = make_summary_charts(df_cross)
    fig_chart.savefig(
        str(Path(OUTPUT_DIR)/'diagnostics'/'detections_per_image.png'),
        dpi=130, bbox_inches='tight'
    )
    plt.close(fig_chart)

    # Cluster size distribution
    if all_cluster_rows:
        df_real = df_all_clusters[
            (~df_all_clusters['is_noise']) &
            (df_all_clusters['total_area_m2'] >= MIN_CLUSTER_AREA_M2)
        ]
        if not df_real.empty:
            fig2, ax2 = plt.subplots(figsize=(9, 4))
            ax2.hist(df_real['total_area_m2'], bins=30,
                     color='steelblue', alpha=0.8, edgecolor='white')
            ax2.set_xlabel('Cluster total area (m²)', fontsize=11)
            ax2.set_ylabel('Count', fontsize=11)
            ax2.set_title('Distribution of ice candidate cluster sizes (all images)',
                          fontsize=11)
            ax2.grid(True, alpha=0.3)
            plt.tight_layout()
            fig2.savefig(
                str(Path(OUTPUT_DIR)/'diagnostics'/'cluster_size_distribution.png'),
                dpi=130, bbox_inches='tight'
            )
            plt.close(fig2)

    # ── Print final summary ───────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("PHASE 5 COMPLETE — SPATIAL ANALYSIS DONE")
    print("=" * 100)
    print(f"  Images processed          : {len(processed_images)}")
    print(f"  Total ice clusters found  : {df_cross['n_clusters'].sum()}")
    print(f"  Total candidate area      : {df_cross['total_cluster_area_m2'].sum():.1f} m²")
    print(f"  Largest single cluster    : {df_cross['largest_cluster_m2'].max():.1f} m²")
    print()
    print("  Top 3 images by cluster area:")
    top3 = df_cross.nlargest(3, 'total_cluster_area_m2')[
        ['date_label', 'n_clusters', 'total_cluster_area_m2', 'mean_ice_score']
    ]
    for _, r in top3.iterrows():
        print(f"    {r['date_label']}  |  {r['n_clusters']} clusters  |  "
              f"{r['total_cluster_area_m2']:.1f} m²  |  score {r['mean_ice_score']:.4f}")
    print()
    print("  Outputs:")
    print(f"    Cluster maps      → {Path(OUTPUT_DIR)/'cluster_maps'}")
    print(f"    Summary charts    → {Path(OUTPUT_DIR)/'diagnostics'}")
    print(f"    clusters.csv      → {Path(OUTPUT_DIR)/'reports'/'clusters.csv'}")
    print(f"    cross_image CSV   → {Path(OUTPUT_DIR)/'reports'/'cross_image_summary.csv'}")
    print(f"    FINAL REPORT      → {Path(OUTPUT_DIR)/'reports'/'final_report.csv'}")
    print()
    print("  ✓ Assignment pipeline complete:")
    print("    Phase 1: Raw OHRC image inspection")
    print("    Phase 2: Preprocessing (NLM + CLAHE, split pipeline for artifacts)")
    print("    Phase 3: Percentile thresholding (p=95) → candidate regions")
    print("    Phase 4: Texture analysis → relative ice confidence scoring")
    print("    Phase 5: DBSCAN spatial clustering → final ice deposit map")
    print()
    print("  Use final_report.csv as your results table in the assignment report.")
    print("  Use cluster_maps/ figures as your visual results.")


if __name__ == "__main__":
    main()
