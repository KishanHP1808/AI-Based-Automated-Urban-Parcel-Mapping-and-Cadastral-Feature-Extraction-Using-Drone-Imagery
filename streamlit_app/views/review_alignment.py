"""Encroachment & Mismatch Review, Alignment Logs (Coarse/ICP/LSA), and Edit Audit Trail."""

from __future__ import annotations

import streamlit as st

from backend.db.models import AlignmentLog, EditHistory, MismatchError, ProcessingRun

from ..helpers import get_db_session, get_project_runs, get_user_projects, safe_error


def render_review_alignment(user_id: int, user_role: str) -> None:
    """Inspect and resolve spatial mismatches, alignment convergence, and HITL audit history."""
    st.subheader("Encroachment Review, Alignment Diagnostics & Audit Trail")

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        proj_list = [(p.id, p.name) for p in projects]

    if not proj_list:
        st.info("Create a project and complete a pipeline run first.")
        return

    proj_map = {f"#{pid} — {pname}": pid for pid, pname in proj_list}
    cur_pid = st.session_state.get("selected_project_id")
    p_idx = next((i for i, (_, pid) in enumerate(proj_map.items()) if pid == cur_pid), 0)
    project_id = proj_map[st.selectbox("Project", list(proj_map.keys()), index=p_idx, key="rev_proj_sel")]
    st.session_state["selected_project_id"] = project_id

    with get_db_session() as db:
        runs = [r for r in get_project_runs(db, project_id) if r.status == "completed"]
        run_map = {f"Run #{r.id} ({r.duration_sec or 0:.1f}s)": r.id for r in runs}

    if not run_map:
        st.info("No completed pipeline runs found in this project.")
        return

    cur_rid = st.session_state.get("selected_run_id")
    r_idx = next((i for i, (_, rid) in enumerate(run_map.items()) if rid == cur_rid), 0)
    run_id = run_map[st.selectbox("Completed Run", list(run_map.keys()), index=r_idx, key="rev_run_sel")]
    st.session_state["selected_run_id"] = run_id

    with get_db_session() as db:
        run_obj = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
        align_summary = (run_obj.summary_json or {}).get("alignment", {}) if run_obj else {}
        mismatches = db.query(MismatchError).filter(MismatchError.run_id == run_id).order_by(MismatchError.id).all()
        align_logs = db.query(AlignmentLog).filter(AlignmentLog.run_id == run_id).order_by(AlignmentLog.id).all()
        edits = db.query(EditHistory).filter(EditHistory.run_id == run_id).order_by(EditHistory.id.desc()).all()

        mm_rows = [
            {
                "ID": m.id,
                "Code": m.mismatch_code,
                "Type": m.mismatch_type,
                "Severity": m.severity,
                "Legacy Parcel": m.legacy_parcel_code or "-",
                "AI Parcel": m.ai_parcel_code or "-",
                "Displacement (m)": m.displacement_m,
                "IoU": m.iou,
                "Encroachment (m²)": m.encroachment_area_sqm,
                "Status": m.status,
                "Suggested Action": m.suggested_action or "",
            }
            for m in mismatches
        ]
        al_rows = [
            {
                "Stage": a.stage,
                "Pre-Align Mean Disp (m)": a.pre_mean_displacement_m,
                "Post-Align Mean Disp (m)": a.post_mean_displacement_m,
                "Checkpoint RMSE (m)": a.checkpoint_rmse_m,
                "Transform Matrix": str(a.transform_matrix_json),
            }
            for a in align_logs
        ]
        ed_rows = [
            {
                "Edit ID": e.id,
                "Parcel": e.parcel_code,
                "Action": e.action,
                "Previous State": e.previous_state,
                "New State": e.new_state,
                "Notes": e.notes or "",
                "Timestamp": e.created_at.isoformat(),
            }
            for e in edits
        ]

    t_mm, t_al, t_ed = st.tabs(["Mismatches & Encroachments", "Coarse / ICP / LSA Alignment", "HITL Edit Audit Trail"])

    with t_mm:
        if not mm_rows:
            st.success("No cadastral mismatches or encroachments flagged for this run.")
        else:
            st.dataframe(mm_rows, use_container_width=True, hide_index=True)
            c1, c2, c3 = st.columns([2, 1, 1])
            mm_opts = {f"#{r['ID']} — {r['Code']} ({r['Type']}, {r['Status']})": r["ID"] for r in mm_rows}
            sel_mm_id = mm_opts[c1.selectbox("Update Mismatch Status", list(mm_opts.keys()))]
            new_status = c2.selectbox("New Status", ["open", "reviewed", "resolved"])
            if c3.button("Update Status", type="primary", use_container_width=True):
                try:
                    with get_db_session() as db:
                        m = db.query(MismatchError).filter(MismatchError.id == sel_mm_id, MismatchError.run_id == run_id).first()
                        if m:
                            m.status = new_status
                            db.commit()
                    st.rerun()
                except Exception as exc:
                    st.error(safe_error(exc))

    with t_al:
        if align_summary:
            st.json(align_summary)
        if al_rows:
            st.dataframe(al_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No alignment log records (requires legacy cadastral overlay during run).")

    with t_ed:
        if ed_rows:
            st.dataframe(ed_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No HITL manual edits recorded on this run yet.")
