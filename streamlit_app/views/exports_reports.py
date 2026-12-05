"""One-Click Downloads for GIS ZIP Bundle, 20-Section Job PDF Report, Parcel CSV, and Parcel PDF."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from backend.db.models import ExportFile, ParcelFinal, ReportRecord
from backend.services.workflow_service import WorkflowError, build_and_save_parcel_pdf

from ..helpers import get_db_session, get_project_runs, get_user_projects, safe_error


def render_exports_reports(user_id: int, user_role: str) -> None:
    """Download QGIS-ready GIS bundles, PDF audit reports, CSV registers, and per-parcel PDFs."""
    st.subheader("GIS Exports & Scientific Audit Reports")

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        proj_list = [(p.id, p.name) for p in projects]

    if not proj_list:
        st.info("Create a project and run the pipeline first.")
        return

    proj_map = {f"#{pid} — {pname}": pid for pid, pname in proj_list}
    cur_pid = st.session_state.get("selected_project_id")
    p_idx = next((i for i, (_, pid) in enumerate(proj_map.items()) if pid == cur_pid), 0)
    project_id = proj_map[st.selectbox("Project", list(proj_map.keys()), index=p_idx, key="exp_proj_sel")]
    st.session_state["selected_project_id"] = project_id

    with get_db_session() as db:
        runs = [r for r in get_project_runs(db, project_id) if r.status == "completed"]
        run_map = {f"Run #{r.id} ({r.duration_sec or 0:.1f}s)": r.id for r in runs}

    if not run_map:
        st.info("No completed pipeline runs in this project yet.")
        return

    cur_rid = st.session_state.get("selected_run_id")
    r_idx = next((i for i, (_, rid) in enumerate(run_map.items()) if rid == cur_rid), 0)
    run_id = run_map[st.selectbox("Completed Extraction Run", list(run_map.keys()), index=r_idx, key="exp_run_sel")]
    st.session_state["selected_run_id"] = run_id

    with get_db_session() as db:
        exp_zip = (
            db.query(ExportFile)
            .filter(ExportFile.run_id == run_id, ExportFile.export_format == "zip_bundle")
            .first()
        )
        rep_pdf = (
            db.query(ReportRecord)
            .filter(ReportRecord.run_id == run_id, ReportRecord.report_type == "job_pdf")
            .first()
        )
        rep_csv = (
            db.query(ReportRecord)
            .filter(ReportRecord.run_id == run_id, ReportRecord.report_type == "job_csv")
            .first()
        )
        parcel_codes = [
            row[0]
            for row in db.query(ParcelFinal.parcel_code)
            .filter(ParcelFinal.run_id == run_id)
            .order_by(ParcelFinal.parcel_code)
            .all()
        ]
        zip_path = Path(exp_zip.file_path) if exp_zip else None
        pdf_path = Path(rep_pdf.file_path) if rep_pdf else None
        csv_path = Path(rep_csv.file_path) if rep_csv else None
        manifest = exp_zip.manifest_json if exp_zip else {}

    c1, c2, c3 = st.columns(3)
    if zip_path and zip_path.is_file():
        c1.download_button(
            "Download GIS Bundle (ZIP)",
            data=zip_path.read_bytes(),
            file_name=zip_path.name,
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )
    else:
        c1.warning("GIS ZIP bundle missing.")

    if pdf_path and pdf_path.is_file():
        c2.download_button(
            "Download 20-Section Job Report (PDF)",
            data=pdf_path.read_bytes(),
            file_name=pdf_path.name,
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    else:
        c2.warning("Job PDF report missing.")

    if csv_path and csv_path.is_file():
        c3.download_button(
            "Download Parcel Register (CSV)",
            data=csv_path.read_bytes(),
            file_name=csv_path.name,
            mime="text/csv",
            use_container_width=True,
        )
    else:
        c3.warning("Job CSV register missing.")

    if manifest:
        with st.expander("QGIS Bundle Manifest & Layer Inventory"):
            st.json(manifest)

    st.markdown("---")
    st.markdown("#### Generate & Download Per-Parcel Legal Advisory PDF Record")
    if parcel_codes:
        cp1, cp2 = st.columns([2, 1])
        chosen_parcel = cp1.selectbox("Parcel Code", parcel_codes, key="exp_parcel_sel")
        if cp2.button("Build Parcel PDF", use_container_width=True):
            try:
                with get_db_session() as db:
                    p_pdf = build_and_save_parcel_pdf(db, run_id=run_id, parcel_code=chosen_parcel)
                st.session_state["exports_parcel_pdf"] = (chosen_parcel, p_pdf.name, p_pdf.read_bytes())
            except (WorkflowError, Exception) as exc:
                st.error(safe_error(exc))

        saved_ppdf = st.session_state.get("exports_parcel_pdf")
        if saved_ppdf and saved_ppdf[0] == chosen_parcel:
            st.download_button(
                f"Download {saved_ppdf[1]}",
                data=saved_ppdf[2],
                file_name=saved_ppdf[1],
                mime="application/pdf",
            )
