"""Comparative Evaluation, Ablation Benchmark Runner, Downloadable Charts, and RF Model Registry."""

from __future__ import annotations

import streamlit as st

from backend.db.models import Dataset, Experiment, ModelVersion, User
from backend.services.auth_service import verify_project_access
from backend.services.workflow_service import WorkflowError, run_ablation_benchmark

from ..helpers import (
    get_db_session,
    get_user_projects,
    render_ablation_chart_png,
    safe_error,
)


def render_evaluation_ablation(user_id: int, user_role: str) -> None:
    """Run ablation studies, render downloadable benchmark PNGs, and inspect RF versions."""
    st.subheader("Comparative Evaluation & Ablation Benchmarks")

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        proj_list = [(p.id, p.name, p.target_crs) for p in projects]

    if not proj_list:
        st.warning("Create a project and upload/attach datasets first.")
        return

    proj_map = {f"#{pid} — {pname} ({pcrs})": pid for pid, pname, pcrs in proj_list}
    cur_pid = st.session_state.get("selected_project_id")
    p_idx = next((i for i, (_, pid) in enumerate(proj_map.items()) if pid == cur_pid), 0)
    project_id = proj_map[st.selectbox("Target Project", list(proj_map.keys()), index=p_idx, key="eval_proj_sel")]
    st.session_state["selected_project_id"] = project_id

    with get_db_session() as db:
        ds_rows = db.query(Dataset).filter(Dataset.project_id == project_id).all()
        orthos = [(d.id, d.name) for d in ds_rows if d.dataset_kind == "orthophoto" and not d.georeferencing_required]
        legacies = [(d.id, d.name) for d in ds_rows if d.dataset_kind == "legacy_cadastral"]
        gts = [(d.id, d.name) for d in ds_rows if d.dataset_kind == "ground_truth"]

        exps = db.query(Experiment).filter(Experiment.project_id == project_id).order_by(Experiment.id.desc()).all()
        exp_data = [
            {
                "id": e.id,
                "name": e.name,
                "description": e.description,
                "created_at": e.created_at.isoformat(),
                "results": [
                    {
                        "method_key": r.method_key,
                        "label": r.label,
                        "execution_mode": r.execution_mode,
                        "sam_used": r.sam_used,
                        "runtime_sec": r.runtime_sec,
                        "metrics": r.metrics_json or {},
                    }
                    for r in e.results
                ],
            }
            for e in exps
        ]

        models = db.query(ModelVersion).order_by(ModelVersion.id.desc()).all()
        model_data = [
            {
                "id": m.id,
                "name": m.name,
                "type": m.model_type,
                "version": m.version_tag,
                "active": m.is_active,
                "metrics": m.metrics_json or {},
            }
            for m in models
        ]

    with st.expander("Run New Comparative Ablation Study", expanded=(not exp_data)):
        with st.form("run_ablation_form"):
            exp_name = st.text_input("Benchmark Title", value="Comparative Ablation Benchmark")
            c1, c2, c3 = st.columns(3)
            ortho_id = (
                {f"#{i} — {n}": i for i, n in orthos}[c1.selectbox("Orthophoto", [f"#{i} — {n}" for i, n in orthos])]
                if orthos
                else None
            )
            l_opts = {"None": None, **{f"#{i} — {n}": i for i, n in legacies}}
            g_opts = {"None": None, **{f"#{i} — {n}": i for i, n in gts}}
            leg_id = l_opts[c2.selectbox("Legacy Vector", list(l_opts.keys()), index=1 if len(l_opts) > 1 else 0)]
            gt_id = g_opts[c3.selectbox("Ground Truth", list(g_opts.keys()), index=1 if len(g_opts) > 1 else 0)]
            seed = int(st.number_input("Seed", min_value=1, max_value=99999, value=42, key="ablation_seed"))

            if st.form_submit_button("Run Ablation Benchmark Suite", type="primary", disabled=(ortho_id is None)):
                with st.spinner("Evaluating Classical vs SAM+RF vs Full System + Ablations..."):
                    try:
                        with get_db_session() as db:
                            user = db.query(User).filter(User.id == user_id).first()
                            proj = verify_project_access(project_id, user, db)
                            run_ablation_benchmark(
                                db,
                                project=proj,
                                name=exp_name.strip() or "Comparative Ablation Benchmark",
                                orthophoto_dataset_id=ortho_id,  # type: ignore[arg-type]
                                legacy_dataset_id=leg_id,
                                ground_truth_dataset_id=gt_id,
                                seed=seed,
                            )
                        st.success("Ablation benchmark suite completed.")
                        st.rerun()
                    except (WorkflowError, Exception) as exc:
                        st.error(safe_error(exc))

    if exp_data:
        st.markdown("#### Recorded Evaluation Benchmarks")
        exp_opts = {f"#{e['id']} — {e['name']} ({e['created_at'][:10]})": e for e in exp_data}
        chosen_exp = exp_opts[st.selectbox("Select Experiment", list(exp_opts.keys()))]
        st.caption(chosen_exp["description"] or "")

        rows = []
        for r in chosen_exp["results"]:
            m = r["metrics"]
            rows.append(
                {
                    "Method": r["label"],
                    "Execution Mode": r["execution_mode"],
                    "SAM": "Yes" if r["sam_used"] else "Fallback",
                    "Runtime (s)": round(r["runtime_sec"], 3),
                    "Mean IoU": m.get("mean_iou"),
                    "Boundary F1": m.get("boundary_f1"),
                    "Accuracy": m.get("accuracy") or m.get("parcel_f1"),
                    "Parcels": m.get("parcel_count"),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)

        if chosen_exp["results"]:
            chart_png = render_ablation_chart_png(chosen_exp["results"])
            st.image(chart_png, caption="Ablation Performance Comparison Chart", use_container_width=True)
            st.download_button(
                "Download High-DPI Ablation Chart (PNG — Ready for PPT/Report)",
                data=chart_png,
                file_name=f"ablation_benchmark_exp_{chosen_exp['id']}.png",
                mime="image/png",
            )
    else:
        st.info("No ablation benchmarks executed on this project yet.")

    if model_data:
        st.markdown("#### Random Forest Model Registry")
        st.dataframe(
            [
                {
                    "ID": m["id"],
                    "Name": m["name"],
                    "Version": m["version"],
                    "Val Accuracy": m["metrics"].get("val_accuracy"),
                    "Test Macro F1": m["metrics"].get("test_macro_f1"),
                    "Active": m["active"],
                }
                for m in model_data
            ],
            use_container_width=True,
            hide_index=True,
        )
