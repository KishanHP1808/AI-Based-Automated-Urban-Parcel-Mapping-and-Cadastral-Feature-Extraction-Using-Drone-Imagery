"""Module 6b: Automated 20-Section Job PDF/CSV Reports & Per-Parcel Land-Record Summary PDFs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .config import LEGAL_DISCLAIMER, BoundaryState


def _esc(val: Any) -> str:
    """Escape XML special characters so arbitrary metadata never breaks ReportLab Paragraph."""
    return xml_escape("" if val is None else str(val))


def _kv_table(rows: List[List[str]], col_widths=(62 * mm, 110 * mm)) -> Table:
    tbl = Table(rows, colWidths=list(col_widths), hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return tbl


def generate_job_pdf_report(
    report_data: Dict[str, Any],
    output_pdf_path: str | Path,
) -> str:
    """Generate the comprehensive 20-section cadastral analysis PDF report."""
    out = Path(output_pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#0F172A"))
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=11, textColor=colors.HexColor("#1E3A8A"), spaceBefore=8, spaceAfter=4)
    body_style = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=8.8, leading=12)
    warn_style = ParagraphStyle(
        "WarnCustom",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=11.5,
        backColor=colors.HexColor("#FEF2F2"),
        borderColor=colors.HexColor("#DC2626"),
        borderWidth=0.6,
        borderPadding=6,
        textColor=colors.HexColor("#7F1D1D"),
    )

    story: List[Any] = []
    meta = report_data.get("project", {})
    dataset = report_data.get("dataset", {})
    hw = report_data.get("hardware", {})
    seg = report_data.get("segmentation", {})
    cls_info = report_data.get("classification", {})
    vec = report_data.get("vectorization", {})
    occ = report_data.get("occlusion", {})
    align = report_data.get("alignment", {})
    err = report_data.get("error_detection", {})
    qual = report_data.get("quality", {})
    ev = report_data.get("evaluation", {})
    hitl = report_data.get("hitl", {})

    # 1. Title & Legal Disclaimer
    story.append(Paragraph("AI-Based Automated Urban Parcel Mapping &amp; Cadastral Feature Extraction Report", title_style))
    story.append(Paragraph(f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}", body_style))
    story.append(Spacer(1, 5))
    story.append(Paragraph(f"<b>1. LEGAL &amp; SCIENTIFIC GUARDRAIL NOTICE:</b> {_esc(LEGAL_DISCLAIMER)}", warn_style))
    story.append(Spacer(1, 6))

    # 2. Project & Study Area Metadata
    story.append(Paragraph("2. Project & Study Area Metadata", h2_style))
    story.append(
        _kv_table(
            [
                ["Project Name", str(meta.get("name", "N/A"))],
                ["Study Area / Location", str(meta.get("location", "N/A"))],
                ["Run ID & Seed", f"{report_data.get('run_id', 'N/A')} (seed={report_data.get('seed', 42)})"],
                ["Dataset Tag", str(dataset.get("dataset_tag", "USER_DATASET"))],
            ]
        )
    )

    # 3. Input Dataset & CRS Summary
    story.append(Paragraph("3. Input Dataset & CRS Summary", h2_style))
    story.append(
        _kv_table(
            [
                ["Orthophoto Dimensions", f"{dataset.get('width', '?')} x {dataset.get('height', '?')} px ({dataset.get('bands', '?')} bands)"],
                ["Spatial Resolution (GSD)", f"{dataset.get('resolution_m', '?')} m/px"],
                ["Target CRS", str(dataset.get("target_crs", "N/A"))],
                ["Legacy Cadastral Features", str(dataset.get("legacy_count", 0))],
                ["DSM / nDSM Included", str(dataset.get("has_dsm", False))],
            ]
        )
    )

    # 4. Hardware & Execution Mode
    story.append(Paragraph("4. Hardware & Segmentation Execution Mode", h2_style))
    story.append(
        _kv_table(
            [
                ["Compute Device", f"{hw.get('device', 'cpu')} ({hw.get('gpu_name') or 'CPU only'})"],
                ["Execution Mode", str(seg.get("execution_mode", "unknown"))],
                ["SAM Weights Executed", str(seg.get("sam_used", False))],
                ["Fallback / Mode Notes", str(seg.get("fallback_reason") or "SAM ViT-B active")],
            ]
        )
    )

    # 5. Image Quality Assessment
    iq = report_data.get("image_quality", {})
    story.append(Paragraph("5. Image Quality Assessment", h2_style))
    story.append(
        _kv_table(
            [
                ["Overall Quality", str(iq.get("overall_quality", "N/A"))],
                ["Blur (Laplacian Variance)", f"{iq.get('blur_laplacian_var', 'N/A')} ({iq.get('blur_status', '')})"],
                ["Mean Brightness / Contrast", f"{iq.get('mean_brightness', 'N/A')} / {iq.get('contrast_std', 'N/A')}"],
                ["Shadow Fraction", str(iq.get("shadow_fraction", "N/A"))],
            ]
        )
    )

    # 6. Preprocessing & Tiling Summary
    story.append(Paragraph("6. Preprocessing & Overlapping Tiling", h2_style))
    story.append(
        Paragraph(
            f"Applied CLAHE/denoising/edge enhancement per config and tiled into {seg.get('tile_count', 0)} overlapping tiles "
            f"(tile_size={report_data.get('config', {}).get('tile_size', 1024)}, overlap={report_data.get('config', {}).get('tile_overlap', 128)}) "
            "with cross-seam NMS & boundary union stitching.",
            body_style,
        )
    )

    # 7. Segmentation & Feature Extraction Summary
    story.append(Paragraph("7. Segmentation Summary", h2_style))
    story.append(
        _kv_table(
            [
                ["Raw Tile Masks", str(seg.get("raw_mask_count", 0))],
                ["Stitched & Filtered Masks", str(seg.get("filtered_mask_count", 0))],
            ]
        )
    )

    # 8. Random Forest Classification & Feature Importances
    story.append(Paragraph("8. Random Forest Land-Cover Classification", h2_style))
    top_imps = sorted((cls_info.get("feature_importances") or {}).items(), key=lambda kv: kv[1], reverse=True)[:5]
    story.append(
        _kv_table(
            [
                ["RF Model Version", f"{cls_info.get('model_version', 'N/A')} ({cls_info.get('model_source', '')})"],
                ["Kept Parcel Candidates", str(cls_info.get("kept_parcel_related_count", 0))],
                ["Rejected Non-Parcel/Occluders", str(cls_info.get("rejected_noise_or_occluder_count", 0))],
                ["Class Distribution", str(cls_info.get("class_counts", {}))],
                ["Top 5 RF Features", ", ".join([f"{k}={v}" for k, v in top_imps]) or "N/A"],
            ]
        )
    )

    # 9 & 10. Vectorization & Block Grouping
    story.append(Paragraph("9. Vectorization & Conditional Orthogonalization", h2_style))
    story.append(Paragraph("10. Spatial Block Grouping & Persistent IDs", h2_style))
    story.append(
        _kv_table(
            [
                ["Valid Vectorized Parcels", str(vec.get("valid_parcels", 0))],
                ["Spatial Blocks Grouped", str(vec.get("block_count", 0))],
                ["Slivers Removed / Overlaps Fixed", f"{vec.get('slivers_removed', 0)} / {vec.get('overlaps_resolved', 0)}"],
                ["All Geometries Topology Valid", str(vec.get("all_geometries_valid", True))],
            ]
        )
    )

    # 11. Occlusion & Uncertainty
    story.append(Paragraph("11. Occlusion-Aware Recovery & Heuristic Confidence", h2_style))
    story.append(
        _kv_table(
            [
                ["Confidence Formula", str(occ.get("confidence_formula", "N/A"))],
                ["Total Boundary Segments", str(occ.get("total_boundary_segments", 0))],
                ["Inferred Occluded Segments", str(occ.get("occluded_segments", 0))],
                ["Inferred Collinear Bridges", str(occ.get("inferred_bridge_count", 0))],
                ["Mean Boundary Confidence", str(occ.get("mean_boundary_confidence", 0.0))],
                ["Segments Requiring Human Review", str(occ.get("requires_human_review_segments", 0))],
            ]
        )
    )

    # 12 & 13. Alignment & Residuals
    story.append(Paragraph("12. Multi-Stage Alignment (Coarse -> ICP -> Hierarchical LSA)", h2_style))
    story.append(Paragraph("13. Alignment Residuals & Pre/Post Displacement Analysis", h2_style))
    story.append(
        _kv_table(
            [
                ["Pre-Alignment Mean Displacement", f"{align.get('pre_mean_displacement_m', 'N/A')} m"],
                ["Post-Alignment Mean Displacement", f"{align.get('post_mean_displacement_m', 'N/A')} m"],
                ["Pre / Post Boundary RMSE", f"{align.get('pre_rmse_m', 'N/A')} m / {align.get('post_rmse_m', 'N/A')} m"],
                ["LSA Outliers Suppressed", str(align.get("outliers_suppressed", 0))],
                ["Final 2x3 Affine Matrix", str(align.get("final_matrix_2x3", []))],
            ]
        )
    )

    # 14 & 15. Mismatch & Encroachment
    story.append(Paragraph("14. Mismatch & Change Detection Breakdown", h2_style))
    story.append(Paragraph("15. Encroachment Alerts (Exact Overlap Area in sq. m)", h2_style))
    story.append(
        _kv_table(
            [
                ["Total Mismatch Records", str(err.get("total_mismatches", 0))],
                ["Breakdown by Type", str(err.get("breakdown", {}))],
                ["Encroachments Flagged", str(err.get("encroachment_count", 0))],
                ["Total Encroachment Area", f"{err.get('total_encroachment_area_sqm', 0.0)} sq. m"],
                ["Topology Issues Found", str(err.get("topology_issue_count", 0))],
            ]
        )
    )

    # 16. Quality Metrics
    story.append(Paragraph("16. Parcel Geometric Quality Summary", h2_style))
    story.append(
        _kv_table(
            [
                ["Total Mapped Area", f"{qual.get('total_area_sqm', 0.0)} sq. m"],
                ["Mean Parcel Area", f"{qual.get('mean_area_sqm', 0.0)} sq. m"],
                ["Mean Compactness / Rectangularity", f"{qual.get('mean_compactness', 0.0)} / {qual.get('mean_rectangularity', 0.0)}"],
                ["Mean Elongation", str(qual.get("mean_elongation", 1.0))],
            ]
        )
    )

    # 17. Ground-Truth Evaluation
    story.append(Paragraph("17. Ground-Truth Accuracy Evaluation", h2_style))
    if ev.get("available"):
        m = ev.get("metrics") or {}
        story.append(
            _kv_table(
                [
                    ["Evaluation Status", str(ev.get("status"))],
                    ["Area IoU / F1", f"{m.get('area_iou')} / {m.get('f1')}"],
                    ["Boundary F1 (@0.5m / @1.0m)", f"{m.get('boundary_f1_0_5m')} / {m.get('boundary_f1_1_0m')}"],
                    ["Mean Hausdorff / RMSE", f"{m.get('mean_hausdorff_m')} m / {m.get('rmse_m')} m"],
                ]
            )
        )
    else:
        story.append(
            Paragraph(
                f"<b>Status:</b> {_esc(ev.get('status', 'Unavailable (reference dataset required)'))}. "
                f"Required input: {_esc(ev.get('required_file', 'Reference polygon layer'))}.",
                body_style,
            )
        )

    # 18. HITL & Time Saved
    story.append(Paragraph("18. Human-in-the-Loop (HITL) Review & Time-Saved Benchmark", h2_style))
    story.append(
        _kv_table(
            [
                ["Automated Pipeline Runtime", f"{hitl.get('automated_runtime_sec', 0.0)} sec"],
                ["Manual Digitization Baseline", f"{hitl.get('manual_baseline_sec', 0.0)} sec (240 sec/parcel)"],
                ["Estimated Time Saved", f"{hitl.get('time_saved_sec', 0.0)} sec ({hitl.get('time_saved_pct', 0.0)}%)"],
                ["Manual Edits Logged", str(hitl.get("manual_edits_count", 0))],
            ]
        )
    )

    # 19. Limitations
    story.append(Paragraph("19. Methodological Limitations & Boundary States", h2_style))
    story.append(
        Paragraph(
            f"Boundary States Enforced: {', '.join([s.value for s in BoundaryState])}. "
            "Dense tree canopies, building shadows, and narrow alleyways reduce optical edge visibility. "
            "All occluded segments remain advisory hypotheses until field or HITL verification.",
            body_style,
        )
    )

    # 20. Field Verification Checklist
    story.append(Paragraph("20. Field Verification Checklist (Priority Review Items)", h2_style))
    checklist = report_data.get("field_checklist") or []
    if checklist:
        rows = [["Parcel ID", "Reason / Flag", "Suggested Action"]]
        for item in checklist[:25]:
            rows.append([str(item.get("parcel_id", "")), str(item.get("reason", "")), str(item.get("action", ""))])
        story.append(_kv_table(rows, col_widths=(32 * mm, 52 * mm, 88 * mm)))
    else:
        story.append(Paragraph("No high-priority occluded or mismatch items flagged in this run.", body_style))

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm)
    doc.build(story)
    return str(out)


def generate_job_csv_report(
    parcel_rows: List[Dict[str, Any]],
    output_csv_path: str | Path,
) -> str:
    """Export parcel-level summary metrics and boundary states to CSV."""
    out = Path(output_csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(parcel_rows)
    if "legal_disclaimer" not in df.columns:
        df["legal_disclaimer"] = "ADVISORY_NON_LEGAL_DRAFT_ONLY"
    df.to_csv(out, index=False)
    return str(out)


def generate_parcel_pdf_report(
    parcel_data: Dict[str, Any],
    output_pdf_path: str | Path,
) -> str:
    """Generate a single-parcel land-record style advisory summary PDF."""
    out = Path(output_pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story: List[Any] = [
        Paragraph(f"Parcel Advisory Record: {_esc(parcel_data.get('parcel_id', 'PARCEL'))}", styles["Heading1"]),
        Paragraph(_esc(LEGAL_DISCLAIMER), styles["BodyText"]),
        Spacer(1, 8),
        _kv_table(
            [
                ["Parcel ID", str(parcel_data.get("parcel_id", "N/A"))],
                ["Block ID", str(parcel_data.get("block_id", "N/A"))],
                ["Boundary State", str(parcel_data.get("boundary_state", "N/A"))],
                ["Land Class", str(parcel_data.get("land_class", "N/A"))],
                ["Area (sq. m)", str(parcel_data.get("area_sqm", "N/A"))],
                ["Perimeter (m)", str(parcel_data.get("perimeter_m", "N/A"))],
                ["Compactness / Rectangularity", f"{parcel_data.get('compactness', 'N/A')} / {parcel_data.get('rectangularity', 'N/A')}"],
                ["Mean Boundary Confidence", str(parcel_data.get("confidence_score", "N/A"))],
                ["Mismatch Status", str(parcel_data.get("mismatch_type", "Matched/Pending"))],
                ["Encroachment Area (sq. m)", str(parcel_data.get("encroachment_area_sqm", 0.0))],
                ["Review Notes", str(parcel_data.get("notes", "None"))],
            ]
        ),
    ]
    doc = SimpleDocTemplate(str(out), pagesize=A4)
    doc.build(story)
    return str(out)
