"""Unified End-to-End Orchestrator for all 6 Cadastral AI/GIS Modules."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import cv2
import geopandas as gpd
import numpy as np
import rasterio

from .alignment import align_legacy_to_ai
from .classification import SegmentClassifier
from .config import LEGAL_DISCLAIMER, PipelineConfig, detect_hardware, seed_everything, to_serializable
from .error_detection import detect_mismatches_and_encroachments
from .evaluation import evaluate_against_ground_truth
from .exports import export_layer_formats
from .occlusion import analyze_boundaries_and_occlusions
from .preprocessing import (
    compute_image_quality,
    enhance_orthophoto,
    inspect_raster,
    load_and_reproject_vector,
    read_rgb_and_transform,
    reproject_raster,
)
from .quality import enrich_parcels_with_quality_metrics
from .reports import generate_job_csv_report, generate_job_pdf_report
from .segmentation import Segmenter
from .vectorization import vectorize_classified_segments

StageCallback = Optional[Callable[[str, int, str, Dict[str, Any]], None]]


def _save_preview_png(arr: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Downscale large previews cleanly for web UI
    h, w = arr.shape[:2]
    max_dim = 1400
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    if arr.ndim == 2:
        cv2.imwrite(str(path), arr)
    else:
        cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return str(path)


def run_full_pipeline(
    orthophoto_path: str | Path,
    output_dir: str | Path,
    config: Optional[PipelineConfig] = None,
    legacy_cadastral_path: Optional[str | Path] = None,
    ground_truth_path: Optional[str | Path] = None,
    dsm_path: Optional[str | Path] = None,
    project_name: str = "Urban Cadastral Project",
    location: str = "Karnataka, India",
    run_id: str = "RUN-0001",
    dataset_tag: str = "USER_DATASET",
    stage_callback: StageCallback = None,
) -> Dict[str, Any]:
    """Execute the full 6-module urban parcel mapping & cadastral extraction pipeline."""
    cfg = config or PipelineConfig()
    seed_everything(cfg.seed)
    t_start = time.perf_counter()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware(cfg.sam_checkpoint_path, cfg.detector_checkpoint_path)

    def _emit(stage: str, pct: int, msg: str, payload: Optional[Dict[str, Any]] = None) -> None:
        if stage_callback:
            stage_callback(stage, pct, msg, payload or {})

    # ------------------------------------------------------------------
    # MODULE 1: Ingestion, CRS Validation & Preprocessing
    # ------------------------------------------------------------------
    _emit("preprocessing", 10, "Inspecting raster CRS, image quality, and enhancing orthophoto...")
    meta = inspect_raster(orthophoto_path)
    if meta.georeferencing_required:
        raise ValueError(
            "GEOREFERENCING_REQUIRED: Input orthophoto lacks CRS or spatial transform. "
            "Complete the interactive GCP georeferencing workflow first."
        )

    working_raster = out_root / "ortho_reprojected.tif"
    meta_proj = reproject_raster(orthophoto_path, working_raster, cfg.target_crs)
    rgb, transform, crs_str = read_rgb_and_transform(working_raster)
    assert crs_str is not None

    ndsm_arr: Optional[np.ndarray] = None
    if dsm_path and Path(dsm_path).is_file():
        dsm_reproj = out_root / "dsm_reprojected.tif"
        dsm_meta = inspect_raster(dsm_path)
        if not dsm_meta.georeferencing_required:
            reproject_raster(dsm_path, dsm_reproj, cfg.target_crs)
            with rasterio.open(dsm_reproj) as dsrc:
                raw_dsm = dsrc.read(1).astype(np.float32)
                if raw_dsm.shape != rgb.shape[:2]:
                    raw_dsm = cv2.resize(raw_dsm, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                ground_est = float(np.percentile(raw_dsm, 10))
                ndsm_arr = np.maximum(raw_dsm - ground_est, 0.0)

    iq_report, shadow_mask = compute_image_quality(rgb, shadow_v_threshold=cfg.shadow_v_threshold)
    enh = enhance_orthophoto(rgb, cfg)

    previews = {
        "original": _save_preview_png(rgb, out_root / "previews" / "original.png"),
        "enhanced": _save_preview_png(enh["enhanced_rgb"], out_root / "previews" / "enhanced.png"),
        "edge_map": _save_preview_png(enh["edge_map"], out_root / "previews" / "edge_map.png"),
        "shadow_map": _save_preview_png((shadow_mask * 255).astype(np.uint8), out_root / "previews" / "shadow_map.png"),
    }

    legacy_gdf: Optional[gpd.GeoDataFrame] = None
    legacy_info: Dict[str, Any] = {}
    if legacy_cadastral_path and Path(legacy_cadastral_path).is_file():
        legacy_gdf, legacy_info = load_and_reproject_vector(legacy_cadastral_path, cfg.target_crs)
        if "parcel_id" not in legacy_gdf.columns:
            legacy_gdf["parcel_id"] = [f"LEG-{i + 1:04d}" for i in range(len(legacy_gdf))]
        legacy_gdf["boundary_state"] = "existing_cadastral"

    gt_gdf: Optional[gpd.GeoDataFrame] = None
    if ground_truth_path and Path(ground_truth_path).is_file():
        gt_gdf, _ = load_and_reproject_vector(ground_truth_path, cfg.target_crs)

    # ------------------------------------------------------------------
    # MODULE 2: Segmentation, RF Classification & Clean Vectorization
    # ------------------------------------------------------------------
    _emit("segmentation", 30, "Running segmentation (SAM ViT-B, trained detector, or classical fallback)...")
    segmenter = Segmenter(cfg)
    seg_res = segmenter.segment_image(enh["enhanced_rgb"], transform, raw_rgb=rgb)

    _emit("classification", 48, "Extracting spectral/texture/geometric features & running Random Forest...")
    px_size_m = float(abs(transform.a))
    classifier = SegmentClassifier(model_path=cfg.rf_model_path, seed=cfg.seed, n_estimators=cfg.rf_n_estimators)
    cls_res = classifier.classify_segments(rgb=rgb, masks=seg_res.masks, pixel_size_m=px_size_m, ndsm=ndsm_arr)

    _emit("vectorization", 60, "Vectorizing masks, conditional orthogonalization, topology cleaning & block grouping...")
    vec_res = vectorize_classified_segments(cls_res.classified_masks, transform, crs_str, cfg)

    # Enrich with Module 5b quality metrics
    qual_res = enrich_parcels_with_quality_metrics(vec_res.parcels_gdf)
    ai_parcels_gdf = qual_res["parcels_gdf"]

    # ------------------------------------------------------------------
    # MODULE 3: Occlusion-Aware Recovery & Heuristic Confidence
    # ------------------------------------------------------------------
    _emit("occlusion", 72, "Detecting canopy/shadow/overhang occlusions & scoring boundary confidence...")
    occ_res = analyze_boundaries_and_occlusions(
        parcels_gdf=ai_parcels_gdf,
        rgb=rgb,
        edge_map=enh["edge_map"],
        full_transform=transform,
        crs=crs_str,
        config=cfg,
        existing_cadastral_gdf=legacy_gdf,
        ndsm=ndsm_arr,
    )

    # ------------------------------------------------------------------
    # MODULE 4: Multi-Stage Cadastral Alignment (Coarse -> ICP -> LSA)
    # ------------------------------------------------------------------
    _emit("alignment", 82, "Running Coarse -> ICP -> Hierarchical LSA alignment...")
    if legacy_gdf is not None and len(legacy_gdf) > 0:
        align_res = align_legacy_to_ai(legacy_gdf, ai_parcels_gdf, cfg)
        adjusted_gdf = align_res.adjusted_legacy_gdf
        disp_gdf = align_res.displacement_vectors_gdf
    else:
        align_res = None
        adjusted_gdf = gpd.GeoDataFrame(columns=["parcel_id", "boundary_state", "geometry"], geometry="geometry", crs=crs_str)
        disp_gdf = gpd.GeoDataFrame(columns=["parcel_id", "displacement_m", "dx_m", "dy_m", "geometry"], geometry="geometry", crs=crs_str)

    # ------------------------------------------------------------------
    # MODULE 5: Mismatch Classification, Encroachment & Quality Audit
    # ------------------------------------------------------------------
    _emit("error_detection", 90, "Detecting parcel mismatches, encroachments & topological issues...")
    err_res = detect_mismatches_and_encroachments(
        aligned_legacy_gdf=adjusted_gdf if len(adjusted_gdf) > 0 else gpd.GeoDataFrame(columns=["parcel_id", "geometry"], geometry="geometry", crs=crs_str),
        ai_parcels_gdf=ai_parcels_gdf,
        features_gdf=vec_res.features_gdf,
        config=cfg,
    )

    # Evaluation against GT (or honest Unavailable)
    eval_res = evaluate_against_ground_truth(ai_parcels_gdf, gt_gdf)

    # ------------------------------------------------------------------
    # MODULE 6: Multi-Format Exports & Automated 20-Section Reports
    # ------------------------------------------------------------------
    _emit("reporting", 96, "Generating QGIS-ready exports and 20-section PDF/CSV reports...")
    export_layers = {
        "parcels_ai_detected": ai_parcels_gdf,
        "boundaries_scored": occ_res.boundaries_gdf,
        "boundaries_inferred_occluded": occ_res.inferred_bridges_gdf,
        "land_features": vec_res.features_gdf,
        "occluders": occ_res.occluder_gdf,
        "encroachments": err_res.encroachments_gdf,
    }
    if legacy_gdf is not None and len(legacy_gdf) > 0:
        export_layers["parcels_existing_cadastral"] = legacy_gdf
    if len(adjusted_gdf) > 0:
        export_layers["parcels_auto_adjusted"] = adjusted_gdf
    if len(disp_gdf) > 0:
        export_layers["displacement_vectors"] = disp_gdf

    export_info = export_layer_formats(
        layers=export_layers,
        output_dir=out_root / "exports",
        bundle_name=f"{run_id}_cadastral_bundle",
        dataset_tag=dataset_tag,
        extra_raster_path=working_raster,
    )

    total_runtime = round(time.perf_counter() - t_start, 3)
    n_parcels = int(len(ai_parcels_gdf))
    manual_baseline_sec = round(n_parcels * cfg.manual_seconds_per_parcel_baseline, 2)
    time_saved_sec = round(max(manual_baseline_sec - total_runtime, 0.0), 2)
    time_saved_pct = round((time_saved_sec / manual_baseline_sec) * 100.0, 2) if manual_baseline_sec > 0 else 0.0

    # Build field verification checklist
    checklist = []
    if len(occ_res.boundaries_gdf) > 0:
        flagged = occ_res.boundaries_gdf[occ_res.boundaries_gdf["requires_human_review"] == True]  # noqa: E712
        for pid in flagged["parcel_id"].unique()[:20]:
            checklist.append(
                {
                    "parcel_id": str(pid),
                    "reason": "Occluded or low-confidence boundary segment",
                    "action": "Inspect dashed overlay and verify boundary corner on site / HITL editor.",
                }
            )
    for m in err_res.mismatches:
        if m["mismatch_type"] in {"Encroachment", "Split", "Merged", "Missing"}:
            checklist.append(
                {
                    "parcel_id": str(m.get("ai_parcel_id") or m.get("legacy_parcel_id") or "N/A"),
                    "reason": f"{m['mismatch_type']} ({m['severity']})",
                    "action": m["suggested_action"],
                }
            )

    summary_payload = {
        "run_id": run_id,
        "seed": cfg.seed,
        "legal_disclaimer": LEGAL_DISCLAIMER,
        "project": {"name": project_name, "location": location},
        "dataset": {
            "dataset_tag": dataset_tag,
            "width": meta_proj.width,
            "height": meta_proj.height,
            "bands": meta_proj.bands,
            "resolution_m": round(px_size_m, 4),
            "target_crs": crs_str,
            "bounds": meta_proj.bounds,
            "legacy_count": int(len(legacy_gdf)) if legacy_gdf is not None else 0,
            "has_dsm": ndsm_arr is not None,
        },
        "config": cfg.model_dump(),
        "hardware": hw.model_dump(),
        "image_quality": iq_report.__dict__,
        "previews": previews,
        "segmentation": {
            "execution_mode": seg_res.execution_mode,
            "sam_used": seg_res.sam_used,
            "fallback_reason": seg_res.fallback_reason,
            "tile_count": seg_res.tile_count,
            "raw_mask_count": seg_res.raw_mask_count,
            "filtered_mask_count": seg_res.filtered_mask_count,
        },
        "classification": {
            "model_version": cls_res.model_version,
            "model_source": cls_res.model_source,
            "class_counts": cls_res.class_counts,
            "kept_parcel_related_count": cls_res.kept_parcel_related_count,
            "rejected_noise_or_occluder_count": cls_res.rejected_noise_or_occluder_count,
            "feature_importances": cls_res.feature_importances,
        },
        "vectorization": vec_res.topology_report,
        "occlusion": occ_res.uncertainty_summary,
        "alignment": {
            "pre_mean_displacement_m": align_res.pre_mean_displacement_m if align_res else None,
            "post_mean_displacement_m": align_res.post_mean_displacement_m if align_res else None,
            "pre_rmse_m": align_res.pre_rmse_m if align_res else None,
            "post_rmse_m": align_res.post_rmse_m if align_res else None,
            "outliers_suppressed": align_res.outliers_suppressed if align_res else 0,
            "final_matrix_2x3": align_res.final_matrix_2x3 if align_res else None,
            "stage_logs": align_res.stage_logs if align_res else [],
            "icp_convergence_history": align_res.icp_convergence_history if align_res else [],
        },
        "error_detection": err_res.summary,
        "mismatches": err_res.mismatches,
        "topology_issues": err_res.topology_issues,
        "quality": qual_res["summary"],
        "evaluation": eval_res,
        "hitl": {
            "automated_runtime_sec": total_runtime,
            "manual_baseline_sec": manual_baseline_sec,
            "time_saved_sec": time_saved_sec,
            "time_saved_pct": time_saved_pct,
            "manual_edits_count": 0,
        },
        "field_checklist": checklist,
        "exports": export_info,
    }

    pdf_path = generate_job_pdf_report(summary_payload, out_root / "reports" / f"{run_id}_report.pdf")
    parcel_rows = ai_parcels_gdf.drop(columns=["geometry"]).to_dict(orient="records") if len(ai_parcels_gdf) > 0 else []
    csv_path = generate_job_csv_report(parcel_rows, out_root / "reports" / f"{run_id}_parcels.csv")
    summary_payload["reports"] = {"pdf_path": pdf_path, "csv_path": csv_path}

    summary_json_path = out_root / "pipeline_summary.json"
    summary_json_path.write_text(json.dumps(to_serializable(summary_payload), indent=2), encoding="utf-8")
    summary_payload["summary_json_path"] = str(summary_json_path)

    _emit("completed", 100, "Pipeline completed successfully.")
    return {
        "summary": summary_payload,
        "layers": export_layers,
        "working_raster": str(working_raster),
        "classified_segments": cls_res.classified_masks,
    }
