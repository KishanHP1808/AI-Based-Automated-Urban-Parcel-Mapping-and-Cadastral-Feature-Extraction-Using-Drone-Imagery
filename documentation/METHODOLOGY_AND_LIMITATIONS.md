# Methodology, Literature Adaptation & Scientific Limitations

## 1. Literature Foundation & Practical Adaptations

1. **Suwardhi et al. (2025)** — *"An Automated Framework for Cadastral Parcel Adjustment Using UAV Orthophotos, SAM, and ICP"* (`DOI: 10.5194/isprs-archives-XLVIII-2-W11-2025-277-2025`)
   - **Adopted:** Overlapping orthophoto tiling, SAM ViT-B segmentation, Random Forest classification, conditional orthogonalization, parcel/block grouping, ICP fine registration, 3-level Hierarchical Least Squares Adjustment (unweighted affine → Huber IRLS → data-snooping outlier suppression), and residual analysis.
   - **Adaptation:** Added an explicit, logged CPU fallback (`classical_watershed_fallback` using Felzenszwalb + SLIC Watershed) when CUDA GPU or SAM weights are unavailable, and added monotonic trimmed-RMSE guards in ICP/LSA to prevent noisy interior courtyard contours from skewing block adjustment.
2. **Grift, Persello, & Koeva (2026)** — *"From Pixels to Vectorized Cadastral Boundaries: Deep Learning-Based Automated Delineation"*
   - **Adopted:** Morphological post-processing (`OPEN` + `CLOSE`), topology-preserving Douglas-Peucker simplification, vertex snapping, sliver removal, and `Boundary F1 @0.5 m` & `@1.0 m` evaluation tolerances.
   - **Adaptation:** Enforced **conditional** orthogonalization (`ortho_tolerance_deg = 12°`) so diagonal or irregular urban lots are not distorted into forced rectangles.
3. **Mirzapour et al. (2026)** — *"High-Accuracy UAV Photogrammetry and GIS Integration for 3D Cadastral Data Generation"*
   - **Adopted:** Held-out GCP checkpoint RMSE (`rmse_x`, `rmse_y`, `rmse_xy`) validation and optional DSM/nDSM elevation support (`nDSM = DSM - 10th percentile ground estimate`) for roof overhang occlusion detection and lightweight 3D visualization.

---

## 2. Five Strictly Enforced Boundary States
| State | Meaning | Visual Style |
| :--- | :--- | :--- |
| `existing_cadastral` | Legacy / recorded parcel map | Solid Grey (`#6b7280`) |
| `ai_detected` | AI-extracted from visible UAV features | Solid Blue (`#2563eb`) |
| `inferred_occluded` | Low-confidence suggestion under canopy/shadow/overhang | **Dashed Red/Amber (`#dc2626`)** |
| `auto_adjusted` | Legacy map registered via Coarse + ICP + LSA | Solid Orange (`#f97316`) |
| `manually_verified` | Human-in-the-loop reviewed & approved | Solid Green (`#16a34a`) |

---

## 3. Heuristic Confidence Formula (Module 3)
Every boundary segment receives a transparent heuristic confidence score in `[0, 1]`:

$$\text{Confidence} = 0.40 \cdot E_{\text{grad}} + 0.30 \cdot (1 - F_{\text{occ}}) + 0.20 \cdot P_{\text{RF}} + 0.10 \cdot R_{\text{geom}}$$

where:
- $E_{\text{grad}}$: normalized Scharr edge magnitude sampled along the segment
- $F_{\text{occ}}$: fraction of segment intersecting ExG/VARI vegetation, shadow, or nDSM overhang masks
- $P_{\text{RF}}$: Random Forest class probability
- $R_{\text{geom}}$: geometric segment regularity

Segments under occluders (`F_occ > 0.25`) or extrapolated bridges are strictly capped at `<= 0.48`, labeled `inferred_occluded`, and queued for human verification.

---

## 4. Known Limitations & Legal Disclaimer
- **Non-Legal Advisory Status:** Outputs are analytical drafts only and carry **no statutory or cadastral survey authority**.
- **Occlusion Ceiling:** Optical RGB UAV imagery cannot observe ground compound walls beneath dense unbroken tree canopies; inferred bridges are geometric hypotheses only.
- **Bootstrap RF Prior:** Until site-specific labeled samples are trained via `/api/training/random-forest`, the out-of-the-box RF relies on documented physical spectral/geometric prototype priors (`bootstrap_physical_rf_v1`).
- **Ground-Truth Requirement:** Without uploaded reference polygons, evaluation metrics strictly report `Unavailable (reference dataset required)`.
