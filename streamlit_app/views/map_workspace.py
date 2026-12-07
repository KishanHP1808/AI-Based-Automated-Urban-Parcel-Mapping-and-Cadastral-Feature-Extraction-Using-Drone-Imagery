"""Interactive Folium GIS Map Workspace, Location & Surroundings Explorer, HITL Editing, and Explainability."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import folium
from folium.plugins import MeasureControl, MousePosition
import streamlit as st
from streamlit_folium import st_folium

from backend.db.models import Dataset, ParcelFinal, ProcessingRun, User
from backend.services.integrations_service import (
    fetch_nearby_surroundings_unified,
    geolocate_ip_geoapify,
    reverse_geocode_geoapify,
    search_location_unified,
)
from backend.services.pipeline_service import build_leaflet_geojson_bundle
from backend.services.workflow_service import (
    WorkflowError,
    apply_parcel_hitl_update,
    build_and_save_parcel_pdf,
    merge_parcels_by_codes,
    undo_parcel_hitl_edit,
)
from core_pipeline.config import BoundaryState

from ..helpers import (
    BOUNDARY_STATE_META,
    dataset_preview_bytes,
    get_db_session,
    get_project_runs,
    get_user_projects,
    init_location_state,
    render_feature_importance_chart_png,
    render_time_saved_chart_png,
    run_async,
    safe_error,
)

BASEMAP_TILES = {
    "OpenStreetMap (Fast Standard)": {
        "tiles": "OpenStreetMap",
        "attr": "OpenStreetMap contributors",
        "max_native": 19,
    },
    "CartoDB Positron (Ultra-Fast Light)": {
        "tiles": "CartoDB positron",
        "attr": "CartoDB & OpenStreetMap contributors",
        "max_native": 19,
    },
    "Esri Satellite Imagery": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri, Maxar, Earthstar Geographics",
        "max_native": 18,
    },
}


def _render_boundary_legend() -> None:
    pills = []
    for meta in BOUNDARY_STATE_META.values():
        pills.append(
            f"<span class='legend-pill'>"
            f"<span class='legend-swatch' style='background:{meta['color']};'></span>"
            f"{meta['label']}"
            f"</span>"
        )
    pills.append(
        "<span class='legend-pill'><span class='legend-swatch' style='background:#dc2626;'></span>Encroachment / Mismatch</span>"
    )
    st.markdown("".join(pills), unsafe_allow_html=True)


def _style_for_state(state: str, fill_opacity: float = 0.25) -> Dict[str, Any]:
    meta = BOUNDARY_STATE_META.get(state, BOUNDARY_STATE_META[BoundaryState.AI_DETECTED.value])
    style = {
        "color": meta["color"],
        "fillColor": meta["color"],
        "weight": meta["weight"],
        "fillOpacity": fill_opacity,
    }
    if meta["dash"]:
        style["dashArray"] = meta["dash"]
    return style


def _feature_lat_lon_row(feat: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    props = feat.get("properties") or {}
    geom = feat.get("geometry") or {}
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    lat = lon = None
    if gtype == "Point" and isinstance(coords, list) and len(coords) >= 2:
        lon, lat = float(coords[0]), float(coords[1])
    elif gtype in {"Polygon", "MultiPolygon", "LineString"}:
        from shapely.geometry import shape

        try:
            c = shape(geom).centroid
            lon, lat = float(c.x), float(c.y)
        except Exception:
            return None
    elif feat.get("lat") is not None and feat.get("lon") is not None:
        lat, lon = float(feat["lat"]), float(feat["lon"])
    if lat is None or lon is None:
        return None
    return {
        "name": props.get("name") or feat.get("name") or "Landmark",
        "kind": props.get("kind") or props.get("category") or "POI",
        "address": props.get("address") or "",
        "source": props.get("source") or "",
        "lat": round(lat, 7),
        "lon": round(lon, 7),
    }


def _add_surroundings_to_map(fmap: folium.Map, lat: float, lon: float, radius_m: float, label: str, items: List[Dict[str, Any]]) -> None:
    folium.Circle(
        location=[lat, lon],
        radius=radius_m,
        color="#526430",
        weight=2,
        fill=True,
        fill_color="#8b5cf6",
        fill_opacity=0.08,
        tooltip=f"Survey Scan Radius: {int(radius_m)}m",
    ).add_to(fmap)

    folium.Marker(
        location=[lat, lon],
        tooltip=f"Current / Selected Location: {label} ({lat:.7f}, {lon:.7f})",
        popup=folium.Popup(f"<b>Active Focus</b><br>{label}<br>({lat:.7f}, {lon:.7f})", max_width=280),
        icon=folium.Icon(color="purple", icon="crosshairs", prefix="fa"),
    ).add_to(fmap)

    for raw in items[:60]:
        row = _feature_lat_lon_row(raw)
        if not row:
            continue
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=5,
            color="#1d4ed8",
            fill=True,
            fill_color="#3b82f6",
            fill_opacity=0.85,
            tooltip=f"{row['name']} [{row['kind']}]",
        ).add_to(fmap)


def render_map_workspace(user_id: int, user_role: str) -> None:
    """Render Interactive Folium Map Workspace with Location/Surroundings + Cadastral HITL."""
    st.subheader("Interactive GIS Map Workspace & Location Explorer")
    _render_boundary_legend()

    exp_lat, exp_lon, exp_label = init_location_state()

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        proj_ids = [(p.id, p.name, p.target_crs) for p in projects]

    selected_run_id: Optional[int] = st.session_state.get("selected_run_id")
    if proj_ids:
        proj_map = {f"#{pid} — {pname} ({pcrs})": (pid, pcrs) for pid, pname, pcrs in proj_ids}
        cur_pid = st.session_state.get("selected_project_id")
        p_idx = next((i for i, (_, (pid, _)) in enumerate(proj_map.items()) if pid == cur_pid), 0)
        c_p, c_r, c_b = st.columns([2, 2, 2])
        chosen_p_lbl = c_p.selectbox("Project", list(proj_map.keys()), index=p_idx, key="map_proj_sel")
        project_id, project_crs = proj_map[chosen_p_lbl]
        st.session_state["selected_project_id"] = project_id

        with get_db_session() as db:
            runs = [r for r in get_project_runs(db, project_id) if r.status == "completed"]
            run_opts = {f"Run #{r.id} ({r.duration_sec or 0:.1f}s — {r.execution_mode})": r.id for r in runs}

        if run_opts:
            r_idx = next((i for i, (_, rid) in enumerate(run_opts.items()) if rid == selected_run_id), 0)
            chosen_r_lbl = c_r.selectbox("Completed Extraction Run", list(run_opts.keys()), index=r_idx, key="map_run_sel")
            selected_run_id = run_opts[chosen_r_lbl]
            st.session_state["selected_run_id"] = selected_run_id
        else:
            c_r.info("No completed extraction run in this project yet — using Location Explorer mode.")
            selected_run_id = None
        basemap_name = c_b.selectbox("Basemap Layer", list(BASEMAP_TILES.keys()), index=0, key="map_basemap")
    else:
        project_id, project_crs = None, "EPSG:32643"
        selected_run_id = None
        basemap_name = st.selectbox("Basemap Layer", list(BASEMAP_TILES.keys()), index=0, key="map_basemap")

    # Location & Local Surroundings Search Toolbar (Never Berlin default)
    with st.expander("Current Location & Local Surroundings Finder", expanded=(selected_run_id is None)):
        lc1, lc2, lc3 = st.columns([3, 1, 1])
        search_q = lc1.text_input("Search Place, Neighborhood, or Address", placeholder="e.g., Thandavapura, Mysuru or Indiranagar, Bengaluru", key="loc_search_q")
        radius_m = int(lc2.slider("Radius (m)", 150, 1500, 380, 50))
        if lc3.button("Search & Scan", use_container_width=True):
            if search_q.strip():
                with st.spinner("Searching place and local surroundings..."):
                    try:
                        hits = run_async(search_location_unified(search_q.strip(), max_results=3))
                        items = hits.get("results") or []
                        if items:
                            top = items[0]
                            exp_lat = float(top["lat"])
                            exp_lon = float(top["lon"])
                            exp_label = str(top.get("label") or search_q.strip())
                            st.session_state["explore_lat"] = exp_lat
                            st.session_state["explore_lon"] = exp_lon
                            st.session_state["explore_label"] = exp_label
                            sur = run_async(fetch_nearby_surroundings_unified(exp_lat, exp_lon, radius_m=radius_m))
                            st.session_state["explore_surroundings"] = sur.get("features") or []
                            st.session_state["map_focus_mode"] = "Explore Location"
                            st.rerun()
                        else:
                            st.warning("No matching locations returned.")
                    except Exception as exc:
                        st.error(safe_error(exc))

        b1, b2, b3 = st.columns(3)
        if b1.button("Use Current IP Location", use_container_width=True):
            try:
                res = run_async(geolocate_ip_geoapify(None))
                if res.get("lat") is not None and res.get("lon") is not None:
                    st.session_state["explore_lat"] = float(res["lat"])
                    st.session_state["explore_lon"] = float(res["lon"])
                    st.session_state["explore_label"] = str(res.get("label") or "Detected Current Location")
                    sur = run_async(fetch_nearby_surroundings_unified(float(res["lat"]), float(res["lon"]), radius_m=radius_m))
                    st.session_state["explore_surroundings"] = sur.get("features") or []
                    st.session_state["map_focus_mode"] = "Explore Location"
                    st.rerun()
                else:
                    st.info("Could not resolve public IP location from server; keeping current survey coordinates.")
            except Exception as exc:
                st.error(safe_error(exc))

        if b2.button("Scan Surroundings at Active Pin", use_container_width=True):
            try:
                sur = run_async(fetch_nearby_surroundings_unified(exp_lat, exp_lon, radius_m=radius_m))
                st.session_state["explore_surroundings"] = sur.get("features") or []
                st.rerun()
            except Exception as exc:
                st.error(safe_error(exc))

        view_modes = ["Cadastral Run Overlay", "Explore Location"] if selected_run_id else ["Explore Location"]
        default_mode = st.session_state.get("map_focus_mode", view_modes[0])
        if default_mode not in view_modes:
            default_mode = view_modes[0]
        focus_mode = b3.radio("Map Center Mode", view_modes, index=view_modes.index(default_mode), horizontal=True)
        st.session_state["map_focus_mode"] = focus_mode

        st.caption(f"Explore Anchor: **{exp_label}** (`{exp_lat:.7f}, {exp_lon:.7f}`) — {len(st.session_state.get('explore_surroundings', []))} nearby features loaded.")

    bundle: Dict[str, Any] = {}
    run_summary: Dict[str, Any] = {}
    run_obj_data: Optional[Dict[str, Any]] = None
    ortho_ds_id: Optional[int] = None
    parcel_rows: List[Dict[str, Any]] = []
    if selected_run_id:
        with get_db_session() as db:
            bundle = build_leaflet_geojson_bundle(selected_run_id, db)
            r_obj = db.query(ProcessingRun).filter(ProcessingRun.id == selected_run_id).first()
            if r_obj:
                run_summary = r_obj.summary_json or {}
                ortho_ds_id = r_obj.orthophoto_dataset_id
                run_obj_data = {
                    "id": r_obj.id,
                    "duration_sec": r_obj.duration_sec,
                    "manual_baseline_sec": r_obj.manual_baseline_sec,
                    "time_saved_sec": r_obj.time_saved_sec,
                }
                p_objs = db.query(ParcelFinal).filter(ParcelFinal.run_id == selected_run_id).order_by(ParcelFinal.parcel_code).all()
                parcel_rows = [
                    {
                        "parcel_code": p.parcel_code,
                        "block_code": p.block_code,
                        "land_class": p.land_class,
                        "boundary_state": p.boundary_state,
                        "area_sqm": p.area_sqm,
                        "perimeter_m": p.perimeter_m,
                        "confidence_score": p.confidence_score,
                        "requires_field_verification": p.requires_field_verification,
                        "is_occluded": p.is_occluded,
                        "notes": p.notes or "",
                    }
                    for p in p_objs
                ]

    # Map + HITL Inspector Layout
    map_col, hitl_col = st.columns([2.2, 1.0]) if selected_run_id else (st.container(), None)

    tile_cfg = BASEMAP_TILES[basemap_name]
    center_lat, center_lon, zoom_start = exp_lat, exp_lon, 17
    wgs_bounds = bundle.get("wgs84_bounds")
    if selected_run_id and st.session_state.get("map_focus_mode") == "Cadastral Run Overlay" and wgs_bounds:
        center_lat = (wgs_bounds[0][0] + wgs_bounds[1][0]) / 2.0
        center_lon = (wgs_bounds[0][1] + wgs_bounds[1][1]) / 2.0
        zoom_start = 18

    with map_col:
        fmap = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=zoom_start,
            max_zoom=22,
            tiles=None,
            control_scale=True,
            prefer_canvas=True,
        )
        folium.TileLayer(
            tiles=tile_cfg["tiles"],
            attr=tile_cfg["attr"],
            name=basemap_name,
            max_zoom=22,
            max_native_zoom=tile_cfg["max_native"],
            detect_retina=True,
        ).add_to(fmap)
        MousePosition(
            position="bottomleft",
            separator=" | Lon: ",
            prefix="Lat: ",
            num_digits=7,
            empty_string="Move cursor for 7-decimal (cm) coordinates",
        ).add_to(fmap)
        MeasureControl(
            position="topleft",
            primary_length_unit="meters",
            secondary_length_unit="centimeters",
            primary_area_unit="sqmeters",
            secondary_area_unit="hectares",
        ).add_to(fmap)

        surroundings = st.session_state.get("explore_surroundings", [])
        if st.session_state.get("map_focus_mode") == "Explore Location" or not selected_run_id:
            _add_surroundings_to_map(fmap, exp_lat, exp_lon, radius_m, exp_label, surroundings)

        if bundle and bundle.get("layers"):
            layers = bundle["layers"]
            toggles = st.columns(5)
            show_final = toggles[0].checkbox("Final Parcels", value=True)
            show_legacy = toggles[1].checkbox("Existing Cadastral", value=True)
            show_adj = toggles[2].checkbox("Auto-Adjusted", value=False)
            show_bnd = toggles[3].checkbox("Boundaries / Occluded", value=True)
            show_enc = toggles[4].checkbox("Encroachments", value=True)

            if show_legacy and layers["parcels_existing_cadastral"]["features"]:
                folium.GeoJson(
                    layers["parcels_existing_cadastral"],
                    name="Existing Cadastral",
                    style_function=lambda _feat: _style_for_state(BoundaryState.EXISTING_CADASTRAL.value, 0.08),
                    tooltip=folium.GeoJsonTooltip(fields=["parcel_code", "area_sqm"], aliases=["Legacy Parcel:", "Area (m²):"]),
                ).add_to(fmap)

            if show_adj and layers["parcels_auto_adjusted"]["features"]:
                folium.GeoJson(
                    layers["parcels_auto_adjusted"],
                    name="Auto-Adjusted (ICP+LSA)",
                    style_function=lambda _feat: _style_for_state(BoundaryState.AUTO_ADJUSTED.value, 0.12),
                    tooltip=folium.GeoJsonTooltip(fields=["parcel_code", "displacement_m"], aliases=["Adjusted Parcel:", "Displacement (m):"]),
                ).add_to(fmap)

            if show_final and layers["parcels_final"]["features"]:
                folium.GeoJson(
                    layers["parcels_final"],
                    name="Final Extracted Parcels",
                    style_function=lambda feat: _style_for_state(feat["properties"].get("boundary_state", "ai_detected"), 0.28),
                    tooltip=folium.GeoJsonTooltip(
                        fields=["parcel_code", "boundary_state", "land_class", "area_sqm", "perimeter_m", "centroid_lat", "centroid_lon"],
                        aliases=["Parcel:", "State:", "Class:", "Area (m²):", "Perimeter (m):", "Centroid Lat:", "Centroid Lon:"],
                    ),
                ).add_to(fmap)

            if show_bnd and layers["boundaries"]["features"]:
                folium.GeoJson(
                    layers["boundaries"],
                    name="Scored & Occluded Boundaries",
                    style_function=lambda feat: _style_for_state(feat["properties"].get("boundary_state", "ai_detected"), 0.0),
                ).add_to(fmap)

            if show_enc and layers["encroachments"]["features"]:
                folium.GeoJson(
                    layers["encroachments"],
                    name="Encroachments & Mismatches",
                    style_function=lambda _feat: {"color": "#dc2626", "fillColor": "#ef4444", "weight": 2.5, "fillOpacity": 0.35},
                    tooltip=folium.GeoJsonTooltip(fields=["mismatch_code", "mismatch_type", "encroachment_area_sqm"], aliases=["Mismatch:", "Type:", "Overlap (m²):"]),
                ).add_to(fmap)

            if wgs_bounds and st.session_state.get("map_focus_mode") == "Cadastral Run Overlay":
                fmap.fit_bounds(wgs_bounds)

        folium.LayerControl(collapsed=True).add_to(fmap)
        map_event = st_folium(
            fmap,
            height=540,
            use_container_width=True,
            key=f"folium_cadastral_{selected_run_id}_{basemap_name}_{st.session_state.get('map_focus_mode')}",
            returned_objects=["last_clicked"],
        )

        if map_event and map_event.get("last_clicked"):
            clk = map_event["last_clicked"]
            clat, clon = float(clk["lat"]), float(clk["lng"])
            last_coord = st.session_state.get("_last_reverse_coord")
            if last_coord != (round(clat, 7), round(clon, 7)):
                st.session_state["_last_reverse_coord"] = (round(clat, 7), round(clon, 7))
                try:
                    rev = run_async(reverse_geocode_geoapify(clat, clon))
                    rev_lbl = rev.get("formatted") or rev.get("label")
                    if rev_lbl:
                        st.session_state["_last_reverse_label"] = f"{rev_lbl} ({clat:.7f}, {clon:.7f})"
                    else:
                        st.session_state["_last_reverse_label"] = f"{clat:.7f}, {clon:.7f}"
                except Exception:
                    st.session_state["_last_reverse_label"] = f"{clat:.7f}, {clon:.7f}"
            if st.session_state.get("_last_reverse_label"):
                st.caption(f"Last Map Click: {st.session_state['_last_reverse_label']}")

    # Surroundings Table (if loaded)
    if surroundings:
        parsed_sur = [r for r in (_feature_lat_lon_row(f) for f in surroundings[:40]) if r]
        if parsed_sur:
            with st.expander(f"Detected Local Surroundings ({len(surroundings)} features within {radius_m}m)", expanded=False):
                st.dataframe(parsed_sur, use_container_width=True, hide_index=True)

    # HITL Inspector & Actions Panel
    if selected_run_id and hitl_col is not None and parcel_rows:
        with hitl_col:
            st.markdown("#### HITL Parcel Inspector")
            codes = [p["parcel_code"] for p in parcel_rows]
            sel_code = st.selectbox("Select Parcel", codes, key="hitl_parcel_code")
            cur = next(p for p in parcel_rows if p["parcel_code"] == sel_code)

            mc1, mc2 = st.columns(2)
            mc1.metric("Area (m²)", f"{cur['area_sqm']:.3f}")
            mc2.metric("Perimeter (m)", f"{cur['perimeter_m']:.3f}")
            st.write(f"**Block:** `{cur['block_code'] or '-'}` | **Class:** `{cur['land_class'] or '-'}`")
            st.write(f"**State:** `{cur['boundary_state']}` | **Conf:** `{cur['confidence_score'] or 0:.3f}`")

            notes_val = st.text_area("Field Verification Notes", value=cur["notes"], key=f"notes_{selected_run_id}_{sel_code}")

            with get_db_session() as db:
                if st.button("Mark Manually Verified", type="primary", use_container_width=True):
                    try:
                        user = db.query(User).filter(User.id == user_id).first()
                        apply_parcel_hitl_update(
                            db,
                            run_id=selected_run_id,
                            parcel_code=sel_code,
                            src_crs=project_crs,
                            editor=user,
                            boundary_state=BoundaryState.MANUALLY_VERIFIED.value,
                            requires_field_verification=False,
                            notes=notes_val,
                            action="verify_parcel",
                        )
                        st.success(f"{sel_code} verified.")
                        st.rerun()
                    except (WorkflowError, Exception) as exc:
                        st.error(safe_error(exc))

                c_occ, c_undo = st.columns(2)
                if c_occ.button("Flag Occluded", use_container_width=True):
                    try:
                        user = db.query(User).filter(User.id == user_id).first()
                        apply_parcel_hitl_update(
                            db,
                            run_id=selected_run_id,
                            parcel_code=sel_code,
                            src_crs=project_crs,
                            editor=user,
                            boundary_state=BoundaryState.INFERRED_OCCLUDED.value,
                            is_occluded=True,
                            requires_field_verification=True,
                            notes=notes_val,
                            action="flag_occluded",
                        )
                        st.rerun()
                    except (WorkflowError, Exception) as exc:
                        st.error(safe_error(exc))

                if c_undo.button("Undo Last Edit", use_container_width=True):
                    try:
                        user = db.query(User).filter(User.id == user_id).first()
                        undo_parcel_hitl_edit(db, run_id=selected_run_id, parcel_code=sel_code, editor=user)
                        st.rerun()
                    except (WorkflowError, Exception) as exc:
                        st.error(safe_error(exc))

                if st.button("Generate Parcel Record PDF", use_container_width=True):
                    try:
                        pdf_path = build_and_save_parcel_pdf(db, run_id=selected_run_id, parcel_code=sel_code)
                        st.session_state["ready_parcel_pdf"] = (sel_code, pdf_path.read_bytes())
                    except Exception as exc:
                        st.error(safe_error(exc))

            if st.session_state.get("ready_parcel_pdf") and st.session_state["ready_parcel_pdf"][0] == sel_code:
                st.download_button(
                    f"Download {sel_code} PDF Record",
                    data=st.session_state["ready_parcel_pdf"][1],
                    file_name=f"{sel_code}_record.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

            with st.expander("Merge Adjacent Parcels"):
                merge_sel = st.multiselect("Select 2+ parcels", codes, max_selections=4)
                if st.button("Merge Selected Parcels", disabled=len(merge_sel) < 2):
                    try:
                        with get_db_session() as db:
                            user = db.query(User).filter(User.id == user_id).first()
                            res = merge_parcels_by_codes(db, run_id=selected_run_id, parcel_codes=merge_sel, editor=user)
                        st.success(f"Merged into {res['parcel_code']} ({res['area_sqm']} m²)")
                        st.rerun()
                    except (WorkflowError, Exception) as exc:
                        st.error(safe_error(exc))

    # Analytics Tabs Below Map
    if selected_run_id:
        st.markdown("---")
        t_tbl, t_prev, t_charts = st.tabs(["Parcel Attribute Register", "4-Stage Orthophoto Previews", "Quality, Time-Saved & RF Explainability"])
        with t_tbl:
            st.dataframe(parcel_rows, use_container_width=True, hide_index=True)

        with t_prev:
            if ortho_ds_id:
                with get_db_session() as db:
                    ds_obj = db.query(Dataset).filter(Dataset.id == ortho_ds_id).first()
                    prevs = {k: dataset_preview_bytes(ds_obj, k) for k in ["original", "enhanced", "edge_map", "shadow_map"]} if ds_obj else {}
                pc1, pc2, pc3, pc4 = st.columns(4)
                for col, key, cap in [
                    (pc1, "original", "Original"),
                    (pc2, "enhanced", "CLAHE Enhanced"),
                    (pc3, "edge_map", "Scharr Edges"),
                    (pc4, "shadow_map", "Shadow Mask"),
                ]:
                    if prevs.get(key):
                        col.image(prevs[key], caption=cap, use_container_width=True)

        with t_charts:
            c_l, c_r = st.columns(2)
            if run_obj_data:
                ts_png = render_time_saved_chart_png(
                    run_obj_data.get("duration_sec"),
                    run_obj_data.get("manual_baseline_sec"),
                )
                c_l.image(ts_png, caption="Automated Pipeline vs 240s/parcel Manual Baseline", use_container_width=True)

            importances = (run_summary.get("classification") or {}).get("feature_importances") or {}
            if importances:
                fi_png = render_feature_importance_chart_png(importances)
                c_r.image(fi_png, caption="Random Forest Geometric & Spectral Feature Importance", use_container_width=True)
            else:
                c_r.info("Feature importance weights appear when Random Forest classification runs on extracted segments.")
