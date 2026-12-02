# VTU Final-Year Project Report, PPT Deck & Viva Defense Guide
**Institution:** Maharaja Institute of Technology Thandavapura (MITT), Mysuru — VTU  
**Program:** B.E. CSE (Artificial Intelligence & Machine Learning)

---

## 1. Recommended VTU Project Report Chapter Outline
1. **Chapter 1: Introduction** — Cadastral digitization bottlenecks in urban India, parallax/registration drift in legacy maps, problem statement, objectives, and non-legal advisory scope.
2. **Chapter 2: Literature Survey** — Detailed synthesis of Suwardhi et al. (2025), Grift, Persello, & Koeva (2026), and Mirzapour et al. (2026), identifying the 6 core research gaps.
3. **Chapter 3: System Architecture & Database Design** — 6-module `core_pipeline/`, FastAPI async runner, PostgreSQL 15 + PostGIS spatial schema (`GIST` indexes, 5 `boundary_state_enum` states), React + Leaflet + Geoman GIS client.
4. **Chapter 4: Methodology & Implementation** —
   - Module 1: CRS validation, CLAHE, overlapping tiling & cross-seam stitching
   - Module 2: SAM ViT-B (FP16) / honest CPU fallback, 26-feature Random Forest, conditional orthogonalization, block grouping
   - Module 3: ExG/VARI/shadow/nDSM occlusion detection & heuristic confidence scoring
   - Module 4: GCP/checkpoint RMSE + Coarse + ICP + 3-level Hierarchical LSA
   - Module 5: IoU/Hausdorff mismatch taxonomy & exact encroachment overlap area (`sq. m`)
   - Module 6: HITL vertex/split/merge/undo, QGIS exports, 20-section PDF report
5. **Chapter 5: Experimental Results & Ablation Analysis** — Comparative evaluation (`Canny+Hough` vs `Seg Only` vs `Seg+RF` vs `Full System`), ablations (`w/o Occlusion`, `w/o ICP`, `w/o LSA`), runtime vs manual digitization baseline (`240 s/parcel`), and honest disclosure of `SYNTHETIC_TEST_ONLY` vs real UAV benchmarks.
6. **Chapter 6: Conclusion & Future Enhancements** — Summary of contributions, field-survey verification workflow, and future SAM 2 / RTK-UAV multi-temporal change integration.

---

## 2. 12-Slide PPT Presentation Structure
1. Title, Team, Guide & VTU Department Context
2. Problem Statement & Legacy Cadastral Shift Challenge
3. Literature Survey & Research Gap Matrix (3 Core Papers)
4. Scientific Honesty & 5 Boundary States Guardrail
5. Unified System Architecture (`core_pipeline/` + PostGIS + FastAPI + React/Leaflet)
6. Module 1 & 2: Tiled SAM ViT-B + 26-Feature Random Forest + Conditional Orthogonalization
7. Module 3: Occlusion-Aware Recovery & Heuristic Confidence Formula
8. Module 4: Coarse → ICP → 3-Level Hierarchical Least Squares Adjustment
9. Module 5: Mismatch Classification & Automatic Encroachment Alerts (`sq. m`)
10. Module 6: Human-in-the-Loop GIS Workspace & QGIS/PDF Exports
11. Experimental Results: Ablations, Runtime Savings & Real Hardware Telemetry
12. Live Demo & Conclusion

---

## 3. Viva Defense Q&A (Likely Examiner Questions)
- **Q1: Why not draw definitive straight lines across tree canopies automatically?**  
  *A:* Drawing unobserved lines as definitive boundaries causes silent hallucination. Our Module 3 detects canopy/shadow/overhang occlusions, caps heuristic confidence `<= 0.48`, styles extrapolated bridges as dashed `inferred_occluded` warnings, and queues them for human verification.
- **Q2: Why conditional orthogonalization instead of forcing every polygon to 90°?**  
  *A:* Urban road corners, triangular plots, and curved boundaries are often non-orthogonal. Our `conditional_orthogonalize_polygon()` only snaps corners within `±12°` of `90°`, preserving true diagonal/irregular geometries.
- **Q3: How do you handle ungeoreferenced PNG/JPG drone exports without guessing CRS?**  
  *A:* `inspect_raster()` checks both `src.crs` and affine transform; if missing, it sets `georeferencing_required=True` and routes the user to the interactive GCP Georeferencing workflow (`>=3` GCPs + held-out checkpoint RMSE validation).
- **Q4: What happens if a machine has no NVIDIA GPU or SAM checkpoint?**  
  *A:* `detect_hardware()` and `Segmenter` transparently report `execution_mode = "classical_watershed_fallback"` (`sam_used = False`) using multi-scale Felzenszwalb + SLIC Watershed—never pretending SAM ran.

---

## 4. 5-Minute Live Demo Script
1. **0:00–0:45 — Dashboard & Guardrails:** Show real DB stats, detected hardware mode, and the non-legal advisory banner; click **Load `SYNTHETIC_TEST_ONLY` & Run Pipeline**.
2. **0:45–1:45 — Upload & GCP Workflow:** Open **Upload & GCP** to show CRS metadata, quality metrics, and the Before/After Scharr edge swipe slider.
3. **1:45–2:30 — Pipeline Monitor:** Show stage-by-stage logs (`preprocessing` → `reporting`) and execution mode disclosure.
4. **2:30–3:45 — Interactive GIS Map Workspace:** Toggle the 5 boundary states, turn on **Confidence Heatmap** and **Observed vs. Inferred** dashed overlays, click a parcel to inspect attributes, edit a vertex or mark `manually_verified`, and open the **Explainability** & **3D DSM** tabs.
5. **3:45–5:00 — Review, Experiments & Exports:** Show an **Encroachment Alert** (`sq. m`), show the **Ablation Benchmark** table, and download the **QGIS-ready ZIP bundle + 20-section PDF report**.
