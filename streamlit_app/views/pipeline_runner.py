"""6-Stage AI/GIS Pipeline Configuration, Execution, and Stage Log Viewer."""

from __future__ import annotations

import streamlit as st

from backend.db.models import Dataset, User
from backend.services.auth_service import verify_project_access
from backend.services.workflow_service import WorkflowError, create_and_execute_pipeline_run_sync

from ..helpers import get_db_session, get_project_runs, get_user_projects, safe_error


def render_pipeline_runner(user_id: int, user_role: str) -> None:
    """Configure and launch the 6-module AI/GIS extraction pipeline."""
    st.subheader("6-Stage AI/GIS Pipeline Runner")

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        proj_list = [(p.id, p.name, p.target_crs) for p in projects]

    if not proj_list:
        st.warning("Create a project first under Projects.")
        return

    proj_map = {f"#{pid} — {pname} ({pcrs})": pid for pid, pname, pcrs in proj_list}
    sel_pid = st.session_state.get("selected_project_id")
    default_idx = next((i for i, (_, pid) in enumerate(proj_map.items()) if pid == sel_pid), 0)
    chosen = st.selectbox("Active Project", list(proj_map.keys()), index=default_idx, key="pipe_proj_sel")
    project_id = proj_map[chosen]
    st.session_state["selected_project_id"] = project_id

    with get_db_session() as db:
        ds_rows = db.query(Dataset).filter(Dataset.project_id == project_id).order_by(Dataset.id.desc()).all()
        datasets = [
            {
                "id": d.id,
                "name": d.name,
                "kind": d.dataset_kind,
                "georeferenced": d.georeferenced,
                "req_gcp": d.georeferencing_required,
            }
            for d in ds_rows
        ]
        runs = get_project_runs(db, project_id)
        run_items = [
            {
                "id": r.id,
                "status": r.status,
                "progress_pct": r.progress_pct,
                "current_stage": r.current_stage,
                "execution_mode": r.execution_mode,
                "sam_used": r.sam_used,
                "duration_sec": r.duration_sec,
                "time_saved_sec": r.time_saved_sec,
                "error_message": r.error_message,
                "summary_json": r.summary_json or {},
                "stages": [
                    {
                        "Stage": s.stage_name,
                        "Status": s.status,
                        "Progress (%)": s.progress_pct,
                        "Log": s.log_text or "",
                    }
                    for s in sorted(r.stages, key=lambda stg: stg.id)
                ],
            }
            for r in runs
        ]

    orthos = [d for d in datasets if d["kind"] == "orthophoto" and not d["req_gcp"]]
    dsms = [d for d in datasets if d["kind"] == "dsm" and not d["req_gcp"]]
    legacies = [d for d in datasets if d["kind"] == "legacy_cadastral"]
    gts = [d for d in datasets if d["kind"] == "ground_truth"]

    with st.form("run_pipeline_form"):
        c1, c2 = st.columns(2)
        if not orthos:
            c1.warning("No georeferenced orthophoto available. Upload & georeference one first.")
            ortho_id = None
        else:
            o_opts = {f"#{d['id']} — {d['name']}": d["id"] for d in orthos}
            ortho_id = o_opts[c1.selectbox("Orthophoto (Required, Georeferenced)", list(o_opts.keys()))]

        none_opt = {"None": None}
        l_opts = {**none_opt, **{f"#{d['id']} — {d['name']}": d["id"] for d in legacies}}
        d_opts = {**none_opt, **{f"#{d['id']} — {d['name']}": d["id"] for d in dsms}}
        g_opts = {**none_opt, **{f"#{d['id']} — {d['name']}": d["id"] for d in gts}}

        legacy_id = l_opts[c2.selectbox("Legacy Cadastral Vector (Optional)", list(l_opts.keys()), index=1 if len(l_opts) > 1 else 0)]
        dsm_id = d_opts[c1.selectbox("Digital Surface Model / DSM (Optional)", list(d_opts.keys()), index=1 if len(d_opts) > 1 else 0)]
        gt_id = g_opts[c2.selectbox("Ground Truth Polygons (Optional)", list(g_opts.keys()), index=1 if len(g_opts) > 1 else 0)]

        with st.expander("Pipeline Hyperparameters & Guardrails", expanded=False):
            p1, p2, p3, p4 = st.columns(4)
            seed = int(p1.number_input("Seed", min_value=1, max_value=99999, value=42))
            tile_size = int(p2.select_slider("Tile Size (px)", options=[256, 512, 1024, 1536, 2048], value=1024))
            ortho_tol = float(p3.slider("Orthogonalization Tol (deg)", 2.0, 25.0, 12.0, 0.5))
            shift_thresh = float(p4.slider("Shift Threshold (m)", 0.1, 3.0, 0.6, 0.05))
            p5, p6, p7 = st.columns(3)
            align_method = p5.selectbox("Alignment Method", ["coarse_icp_lsa", "icp_only", "coarse_only"])
            apply_clahe = p6.checkbox("CLAHE Photometric Enhancement", value=True)
            occ_recovery = p7.checkbox("Vegetation/Shadow Occlusion Bridging", value=True)

        submitted = st.form_submit_button("Execute 6-Stage Extraction Pipeline", type="primary", disabled=(ortho_id is None))
        if submitted and ortho_id is not None:
            cfg = {
                "tile_size": tile_size,
                "ortho_tolerance_deg": ortho_tol,
                "shift_threshold_m": shift_thresh,
                "alignment_method": align_method,
                "apply_clahe": apply_clahe,
                "use_occlusion_recovery": occ_recovery,
            }
            with st.spinner("Running 6 AI/GIS modules (Preprocessing -> SAM/Watershed -> RF -> Occlusion -> ICP/LSA -> Exports)..."):
                try:
                    with get_db_session() as db:
                        user = db.query(User).filter(User.id == user_id).first()
                        project = verify_project_access(project_id, user, db)
                        run = create_and_execute_pipeline_run_sync(
                            db,
                            project=project,
                            orthophoto_dataset_id=ortho_id,
                            legacy_dataset_id=legacy_id,
                            dsm_dataset_id=dsm_id,
                            ground_truth_dataset_id=gt_id,
                            seed=seed,
                            config=cfg,
                        )
                    st.session_state["selected_run_id"] = run.id
                    if run.status == "completed":
                        st.success(f"Pipeline Run #{run.id} completed in {run.duration_sec}s!")
                    else:
                        st.error(f"Pipeline Run #{run.id} ended with status '{run.status}': {run.error_message}")
                    st.rerun()
                except (WorkflowError, Exception) as exc:
                    st.error(safe_error(exc))

    if run_items:
        st.markdown("#### Run History & Stage Trace")
        r_opts = {f"Run #{r['id']} ({r['status']} — {r['duration_sec'] or '?'}s)": r for r in run_items}
        sel_r = r_opts[st.selectbox("Inspect Run Trace", list(r_opts.keys()))]
        st.session_state["selected_run_id"] = sel_r["id"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", sel_r["status"].upper())
        m2.metric("Mode", sel_r["execution_mode"] or "-")
        m3.metric("Runtime", f"{sel_r['duration_sec']:.2f}s" if sel_r["duration_sec"] else "-")
        m4.metric("Time Saved", f"{sel_r['time_saved_sec']:.1f}s" if sel_r["time_saved_sec"] else "-")

        if sel_r["error_message"]:
            st.error(sel_r["error_message"])
        if sel_r["stages"]:
            st.dataframe(sel_r["stages"], use_container_width=True, hide_index=True)
        if sel_r["summary_json"]:
            with st.expander("Full Pipeline Summary JSON"):
                st.json(sel_r["summary_json"])
