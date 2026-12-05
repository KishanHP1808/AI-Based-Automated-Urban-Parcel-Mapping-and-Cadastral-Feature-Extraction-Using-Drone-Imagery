"""Dataset Upload, 4-Stage Quality Previews, Interactive GCP Georeferencing, and Synthetic/Roboflow Loaders."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from backend.db.models import Dataset, User
from backend.services.integrations_service import import_roboflow_dataset

from ..helpers import (
    dataset_preview_bytes,
    get_db_session,
    get_integrations_map,
    get_user_projects,
    safe_error,
)

DATASET_KINDS = ["orthophoto", "dsm", "legacy_cadastral", "ground_truth", "training_tile"]


def _load_project_datasets(project_id: int) -> List[Dict[str, Any]]:
    with get_db_session() as db:
        rows = (
            db.query(Dataset)
            .filter(Dataset.project_id == project_id)
            .order_by(Dataset.created_at.desc())
            .all()
        )
        return [
            {
                "id": d.id,
                "name": d.name,
                "dataset_kind": d.dataset_kind,
                "dataset_tag": d.dataset_tag,
                "file_format": d.file_format,
                "file_path": d.file_path,
                "crs": d.crs,
                "georeferenced": d.georeferenced,
                "georeferencing_required": d.georeferencing_required,
                "width_px": d.width_px,
                "height_px": d.height_px,
                "resolution_m": d.resolution_m,
                "feature_count": d.feature_count,
                "quality_metrics_json": d.quality_metrics_json or {},
                "metadata_json": d.metadata_json or {},
            }
            for d in rows
        ]


def render_upload_gcp(user_id: int, user_role: str) -> None:
    """Upload imagery/vectors, inspect quality previews, and apply GCP georeferencing."""
    st.subheader("Dataset Upload & GCP Georeferencing")

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        proj_list = [(p.id, p.name, p.target_crs) for p in projects]

    if not proj_list:
        st.warning("Create a project first under Projects, or run the Synthetic Demo on Dashboard.")
        return

    proj_map = {f"#{pid} — {pname} ({pcrs})": (pid, pcrs) for pid, pname, pcrs in proj_list}
    default_idx = 0
    sel_pid = st.session_state.get("selected_project_id")
    for i, (_, (pid, _)) in enumerate(proj_map.items()):
        if pid == sel_pid:
            default_idx = i
            break
    chosen_proj = st.selectbox("Target Project", list(proj_map.keys()), index=default_idx)
    project_id, project_crs = proj_map[chosen_proj]
    st.session_state["selected_project_id"] = project_id

    tab_up, tab_prev, tab_gcp, tab_extra = st.tabs(
        ["Upload Imagery / Vector", "4-Stage Quality Previews", "Interactive GCP Georeferencing", "Synthetic / Roboflow Import"]
    )

    with tab_up:
        with st.form("upload_dataset_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            kind = c1.selectbox(
                "Dataset Kind",
                DATASET_KINDS,
                help="Upload drone orthophotos (.tif/.png/.jpg), elevation DSM (.tif), legacy parcel vectors (.geojson/.gpkg/.zip/.kml/.csv), or ground truth.",
            )
            custom_name = c2.text_input("Display Name (optional)", placeholder="Auto-filled from uploaded filename")
            uploaded = st.file_uploader(
                "Choose GeoTIFF, PNG/JPG Drone Image, or Legacy Vector File",
                type=["tif", "tiff", "png", "jpg", "jpeg", "geojson", "json", "gpkg", "shp", "zip", "kml", "csv"],
            )
            if st.form_submit_button("Upload & Inspect Dataset", type="primary"):
                if uploaded is None:
                    st.warning("Please choose a file first.")
                else:
                    try:
                        from backend.services.workflow_service import register_dataset_from_path, save_bytes_for_dataset

                        saved_path = save_bytes_for_dataset(uploaded.name, uploaded.getvalue(), project_id, kind)
                        with get_db_session() as db:
                            ds = register_dataset_from_path(
                                db,
                                project_id=project_id,
                                dataset_kind=kind,
                                file_path=saved_path,
                                target_crs=project_crs,
                                name=custom_name.strip() or uploaded.name,
                            )
                        msg = f"Uploaded '{ds.name}' (Format: {ds.file_format}, CRS: {ds.crs or 'Unset'})."
                        if ds.georeferencing_required:
                            st.warning(f"{msg} This raster requires GCP georeferencing before running the pipeline.")
                        else:
                            st.success(msg)
                        st.rerun()
                    except Exception as exc:
                        st.error(safe_error(exc))

    datasets = _load_project_datasets(project_id)
    if datasets:
        st.markdown("#### Registered Project Datasets")
        st.dataframe(
            [
                {
                    "ID": d["id"],
                    "Name": d["name"],
                    "Kind": d["dataset_kind"],
                    "Tag": d["dataset_tag"],
                    "CRS": d["crs"] or "Unset (Needs GCP)",
                    "Georeferenced": "Yes" if d["georeferenced"] else "No",
                    "Size (px)": f"{d['width_px']}x{d['height_px']}" if d["width_px"] else "-",
                    "Features": d["feature_count"] if d["feature_count"] is not None else "-",
                }
                for d in datasets
            ],
            use_container_width=True,
            hide_index=True,
        )

    orthos = [d for d in datasets if d["dataset_kind"] == "orthophoto"]

    with tab_prev:
        if not orthos:
            st.info("Upload an orthophoto to inspect 4-stage preprocessing previews.")
        else:
            sel_o_lbl = st.selectbox("Select Orthophoto", [f"#{d['id']} — {d['name']}" for d in orthos], key="prev_ortho_sel")
            o_id = int(sel_o_lbl.split("—", 1)[0].strip().lstrip("#"))
            with get_db_session() as db:
                ds_obj = db.query(Dataset).filter(Dataset.id == o_id).first()
                previews = {k: dataset_preview_bytes(ds_obj, k) for k in ["original", "enhanced", "edge_map", "shadow_map"]} if ds_obj else {}
                q = ds_obj.quality_metrics_json if ds_obj else {}

            if q:
                st.json(q)
            c1, c2 = st.columns(2)
            if previews.get("original"):
                c1.image(previews["original"], caption="1. Original Drone Orthophoto", use_container_width=True)
            if previews.get("enhanced"):
                c2.image(previews["enhanced"], caption="2. CLAHE + Denoised Enhanced Image", use_container_width=True)
            c3, c4 = st.columns(2)
            if previews.get("edge_map"):
                c3.image(previews["edge_map"], caption="3. Scharr Cadastral Edge Map", use_container_width=True)
            if previews.get("shadow_map"):
                c4.image(previews["shadow_map"], caption="4. Cast Shadow Detection Map", use_container_width=True)

    with tab_gcp:
        rasters = [d for d in datasets if d["dataset_kind"] in {"orthophoto", "dsm"}]
        if not rasters:
            st.info("Upload an orthophoto or DSM raster to attach Ground Control Points.")
        else:
            sel_r_lbl = st.selectbox("Raster Dataset for GCP Alignment", [f"#{d['id']} — {d['name']} (Georef={d['georeferenced']})" for d in rasters])
            r_id = int(sel_r_lbl.split("—", 1)[0].strip().lstrip("#"))
            r_meta = next(d for d in rasters if d["id"] == r_id)
            w_px = float(r_meta["width_px"] or 1000)
            h_px = float(r_meta["height_px"] or 1000)

            target_crs = st.text_input("Target Metric CRS", value=project_crs, key="gcp_target_crs")
            starter_df = pd.DataFrame(
                [
                    {"label": "GCP-1", "pixel_x": 0.0, "pixel_y": 0.0, "world_x": 679800.0, "world_y": 1361200.0, "is_checkpoint": False},
                    {"label": "GCP-2", "pixel_x": w_px, "pixel_y": 0.0, "world_x": 679800.0 + w_px * 0.15, "world_y": 1361200.0, "is_checkpoint": False},
                    {"label": "GCP-3", "pixel_x": w_px, "pixel_y": h_px, "world_x": 679800.0 + w_px * 0.15, "world_y": 1361200.0 - h_px * 0.15, "is_checkpoint": False},
                    {"label": "GCP-4", "pixel_x": 0.0, "pixel_y": h_px, "world_x": 679800.0, "world_y": 1361200.0 - h_px * 0.15, "is_checkpoint": True},
                ]
            )
            edited_df = st.data_editor(starter_df, num_rows="dynamic", use_container_width=True, key=f"gcp_editor_{r_id}")
            if st.button("Apply Affine GCP Transform & Compute RMSE", type="primary"):
                try:
                    from backend.services.workflow_service import apply_dataset_gcps

                    gcps_data = edited_df.dropna(subset=["label", "pixel_x", "pixel_y", "world_x", "world_y"]).to_dict(orient="records")
                    with get_db_session() as db:
                        ds_obj = db.query(Dataset).filter(Dataset.id == r_id).first()
                        res = apply_dataset_gcps(db, ds=ds_obj, target_crs=target_crs.strip(), gcps_data=gcps_data)
                    geo = res["georeference_result"]
                    st.success(f"Georeferenced '{res['dataset']['name']}' | GCP RMSE: {geo['gcp_rmse_m']:.4f} m | Checkpoint XY RMSE: {geo.get('checkpoint_rmse_xy_m')}")
                    st.json(geo["residuals"])
                except Exception as exc:
                    st.error(safe_error(exc))

    with tab_extra:
        c_s, c_rf = st.columns(2)
        with c_s:
            st.markdown("##### Synthetic Benchmark Bundle (`SYNTHETIC_TEST_ONLY`)")
            synth_seed = int(st.number_input("Seed", min_value=1, max_value=99999, value=42, key="upload_synth_seed"))
            if st.button("Attach Synthetic Orthophoto + DSM + Legacy + GT", use_container_width=True):
                try:
                    from backend.services.auth_service import verify_project_access
                    from backend.services.workflow_service import attach_synthetic_bundle

                    with get_db_session() as db:
                        user = db.query(User).filter(User.id == user_id).first()
                        proj = verify_project_access(project_id, user, db)
                        out = attach_synthetic_bundle(db, project=proj, seed=synth_seed)
                    st.success(f"Attached {len(out['datasets'])} SYNTHETIC_TEST_ONLY datasets to Project #{project_id}.")
                    st.rerun()
                except Exception as exc:
                    st.error(safe_error(exc))

        with c_rf:
            st.markdown("##### Import from Roboflow Universe / Workspace")
            rf_status = get_integrations_map(live=False).get("roboflow", {})
            if not rf_status.get("configured"):
                st.caption("Set `ROBOFLOW_API_KEY` inside `.env` (server-side only) to enable Roboflow dataset imports.")
            else:
                with st.form("roboflow_import_form"):
                    ws = st.text_input("Workspace Slug")
                    rf_proj = st.text_input("Roboflow Project Slug")
                    ver = int(st.number_input("Version", min_value=1, value=1))
                    if st.form_submit_button("Download Roboflow Export"):
                        try:
                            with get_db_session() as db:
                                res = import_roboflow_dataset(
                                    project_id=project_id,
                                    target_crs=project_crs,
                                    db=db,
                                    workspace=ws.strip() or None,
                                    rf_project=rf_proj.strip() or None,
                                    version=str(ver),
                                )
                            st.success("Roboflow dataset imported.")
                            st.json(res)
                        except Exception as exc:
                            st.error(safe_error(exc))
