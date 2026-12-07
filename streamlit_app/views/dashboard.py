"""Dashboard KPIs, hardware diagnostics, and 1-click Synthetic Demo runner."""

from __future__ import annotations

import streamlit as st
from sqlalchemy import func

from backend.db.models import Dataset, ParcelFinal, ProcessingRun, Project, User
from backend.settings import settings
from core_pipeline.config import detect_hardware

from ..helpers import get_db_session, get_user_projects, safe_error


def render_dashboard(user_id: int, user_role: str) -> None:
    """Render overview KPIs, compute telemetry, and quick synthetic end-to-end launch."""
    st.subheader("Cadastral Intelligence Overview")

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        p_ids = [p.id for p in projects] or [-1]

        processed_images = (
            db.query(func.count(Dataset.id))
            .filter(Dataset.project_id.in_(p_ids), Dataset.dataset_kind == "orthophoto")
            .scalar()
            or 0
        )
        runs = (
            db.query(ProcessingRun)
            .filter(ProcessingRun.project_id.in_(p_ids))
            .order_by(ProcessingRun.created_at.desc())
            .all()
        )
        run_ids = [r.id for r in runs] or [-1]
        mapped_parcels = (
            db.query(func.count(ParcelFinal.id))
            .filter(ParcelFinal.run_id.in_(run_ids))
            .scalar()
            or 0
        )
        review_required = (
            db.query(func.count(ParcelFinal.id))
            .filter(
                ParcelFinal.run_id.in_(run_ids),
                ParcelFinal.requires_field_verification == True,  # noqa: E712
            )
            .scalar()
            or 0
        )
        completed_runs = [r for r in runs if r.status == "completed" and r.duration_sec is not None]
        avg_time = round(sum(r.duration_sec for r in completed_runs) / len(completed_runs), 2) if completed_runs else None

        run_rows = [
            {
                "Run ID": r.id,
                "Project ID": r.project_id,
                "Status": r.status,
                "Mode": r.execution_mode or "-",
                "SAM": "Yes" if r.sam_used else "Fallback",
                "Duration (s)": r.duration_sec,
                "Saved vs Manual (s)": r.time_saved_sec,
            }
            for r in runs[:12]
        ]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Projects", len(projects))
    col2.metric("Orthophotos", int(processed_images))
    col3.metric("Mapped Parcels", int(mapped_parcels))
    col4.metric("Review Queue", int(review_required))
    col5.metric("Avg Pipeline Time", f"{avg_time:.1f}s" if avg_time is not None else "N/A")

    hw = detect_hardware(settings.SAM_CHECKPOINT_PATH)
    with st.expander("Compute Hardware & AI Segmentation Engine Status", expanded=True):
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Compute Device", hw.device.upper())
        h2.metric("Execution Mode", hw.recommended_execution_mode)
        h3.metric("PyTorch", "Available" if hw.torch_available else "CPU Fallback")
        h4.metric("SAM Checkpoint", "Loaded" if hw.sam_checkpoint_exists else "Classical Fallback Ready")
        if hw.gpu_name:
            st.caption(f"GPU: {hw.gpu_name} ({hw.gpu_vram_gb or '?'} GB VRAM)")

    st.markdown("---")
    st.markdown("#### Quick Start: Run End-to-End Synthetic Demo (`SYNTHETIC_TEST_ONLY`)")
    st.caption(
        "Generates an EPSG:32643 drone orthophoto, DSM, shifted legacy cadastral parcels, and ground truth, "
        "then executes all 6 AI/GIS modules and populates the interactive map, audit reports, and GIS exports."
    )

    c_seed, c_btn = st.columns([1, 2])
    seed = int(c_seed.number_input("Deterministic Seed", min_value=1, max_value=99999, value=42, step=1))
    if c_btn.button("Load SYNTHETIC_TEST_ONLY & Run 6-Stage AI Pipeline", type="primary", use_container_width=True):
        with st.spinner("Generating synthetic UAV bundle and running 6-stage AI/GIS pipeline..."):
            try:
                from backend.services.workflow_service import (
                    attach_synthetic_bundle,
                    create_and_execute_pipeline_run_sync,
                    create_project_record,
                )

                with get_db_session() as db:
                    user = db.query(User).filter(User.id == user_id).first()
                    if not user:
                        st.error("Active user session missing.")
                        return
                    demo_name = "Karnataka Demo Survey (Synthetic)"
                    project = db.query(Project).filter(Project.id == st.session_state.get("selected_project_id")).first()
                    if project is None:
                        project = (
                            db.query(Project)
                            .filter(Project.owner_id == user.id, Project.name == demo_name)
                            .first()
                        )
                    if project is None:
                        project = create_project_record(
                            db,
                            owner_id=user.id,
                            name=demo_name,
                            study_area="Thandavapura Urban Block",
                            location="Mysuru Region, Karnataka",
                            target_crs="EPSG:32643",
                            description="Auto-created synthetic benchmark project for end-to-end demo.",
                        )

                    bundle = attach_synthetic_bundle(db, project=project, seed=seed)
                    ds_by_kind = {d["dataset_kind"]: d["id"] for d in bundle["datasets"]}
                    run = create_and_execute_pipeline_run_sync(
                        db,
                        project=project,
                        orthophoto_dataset_id=ds_by_kind["orthophoto"],
                        legacy_dataset_id=ds_by_kind.get("legacy_cadastral"),
                        dsm_dataset_id=ds_by_kind.get("dsm"),
                        ground_truth_dataset_id=ds_by_kind.get("ground_truth"),
                        seed=seed,
                    )
                    st.session_state["selected_project_id"] = project.id
                    st.session_state["selected_run_id"] = run.id
                st.success(f"Completed Run #{run.id} on Project #{project.id} ({run.duration_sec}s)! Open Map Workspace or Exports.")
                st.rerun()
            except Exception as exc:
                msg = safe_error(exc)
                if exc.__class__.__name__ == "WorkflowError":
                    st.error(msg)
                else:
                    st.error(f"Pipeline demo failed: {msg}")

    if run_rows:
        st.markdown("#### Recent Processing Runs")
        st.dataframe(run_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No processing runs yet. Click the button above for an instant end-to-end demonstration, or upload real drone imagery under Upload & GCP.")
