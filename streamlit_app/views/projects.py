"""Project CRUD & Survey Workspace Selector."""

from __future__ import annotations

import streamlit as st
from sqlalchemy import func

from backend.db.models import Dataset, ParcelFinal, ProcessingRun, User
from backend.services.auth_service import verify_project_access

from ..helpers import get_db_session, get_user_projects, safe_error

COMMON_CRS_OPTIONS = [
    "EPSG:32643",
    "EPSG:32644",
    "EPSG:32642",
    "EPSG:3857",
    "EPSG:4326",
    "Custom",
]


def render_projects(user_id: int, user_role: str) -> None:
    """Create, browse, select, and delete cadastral survey projects."""
    st.subheader("Survey Projects & Study Areas")

    with st.expander("Create New Cadastral Survey Project", expanded=True):
        with st.form("create_project_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            name = c1.text_input("Project Name", placeholder="e.g., Mysuru Ward-14 UAV Mapping")
            study_area = c2.text_input("Study Area / Block", placeholder="e.g., Thandavapura Urban Corridor")
            c3, c4 = st.columns(2)
            location = c3.text_input("Location", placeholder="e.g., Mysuru, Karnataka")
            crs_choice = c4.selectbox("Target Metric CRS", COMMON_CRS_OPTIONS, index=0)
            custom_crs = ""
            if crs_choice == "Custom":
                custom_crs = st.text_input("Custom EPSG Code", value="EPSG:32643")
            description = st.text_area("Scope & Flight Notes", placeholder="Drone flight altitude, GSD, legacy CAD notes...")

            if st.form_submit_button("Create Project", type="primary"):
                target_crs = custom_crs.strip() if crs_choice == "Custom" else crs_choice
                if not name.strip() or not study_area.strip() or not location.strip():
                    st.warning("Project Name, Study Area, and Location are required.")
                else:
                    try:
                        from backend.services.workflow_service import WorkflowError, create_project_record

                        with get_db_session() as db:
                            p = create_project_record(
                                db,
                                owner_id=user_id,
                                name=name,
                                study_area=study_area,
                                location=location,
                                target_crs=target_crs or "EPSG:32643",
                                description=description,
                            )
                            st.session_state["selected_project_id"] = p.id
                            st.session_state["selected_run_id"] = None
                        st.success(f"Created project '{p.name}' ({p.target_crs}).")
                        st.rerun()
                    except WorkflowError as exc:
                        st.error(safe_error(exc))
                    except Exception as exc:
                        st.error(safe_error(exc))

    with get_db_session() as db:
        projects = get_user_projects(db, user_id, user_role)
        project_cards = []
        for p in projects:
            ds_count = db.query(func.count(Dataset.id)).filter(Dataset.project_id == p.id).scalar() or 0
            run_count = db.query(func.count(ProcessingRun.id)).filter(ProcessingRun.project_id == p.id).scalar() or 0
            latest_run = (
                db.query(ProcessingRun)
                .filter(ProcessingRun.project_id == p.id)
                .order_by(ProcessingRun.created_at.desc())
                .first()
            )
            parcels = 0
            if latest_run:
                parcels = db.query(func.count(ParcelFinal.id)).filter(ParcelFinal.run_id == latest_run.id).scalar() or 0
            project_cards.append(
                {
                    "id": p.id,
                    "name": p.name,
                    "study_area": p.study_area,
                    "location": p.location,
                    "target_crs": p.target_crs,
                    "description": p.description or "",
                    "datasets": int(ds_count),
                    "runs": int(run_count),
                    "latest_run_id": latest_run.id if latest_run else None,
                    "mapped_parcels": int(parcels),
                }
            )

    if not project_cards:
        st.info("No projects created yet. Create a project above or run the Synthetic Demo on Dashboard.")
        return

    st.markdown("#### Existing Projects")
    st.dataframe(
        [
            {
                "ID": p["id"],
                "Name": p["name"],
                "Study Area": p["study_area"],
                "Location": p["location"],
                "Target CRS": p["target_crs"],
                "Datasets": p["datasets"],
                "Runs": p["runs"],
                "Mapped Parcels": p["mapped_parcels"],
            }
            for p in project_cards
        ],
        use_container_width=True,
        hide_index=True,
    )

    c_sel, c_del = st.columns([2, 1])
    options = {f"#{p['id']} — {p['name']} ({p['target_crs']})": p for p in project_cards}
    chosen_lbl = c_sel.selectbox("Active Working Project", list(options.keys()))
    chosen = options[chosen_lbl]
    if c_sel.button("Set Active Project"):
        st.session_state["selected_project_id"] = chosen["id"]
        st.session_state["selected_run_id"] = chosen["latest_run_id"]
        st.success(f"Active project switched to #{chosen['id']} ({chosen['name']}).")
        st.rerun()

    with c_del:
        confirm = st.checkbox(f"Confirm delete #{chosen['id']}", key="confirm_del_proj")
        if st.button("Delete Selected Project", disabled=not confirm):
            try:
                with get_db_session() as db:
                    user = db.query(User).filter(User.id == user_id).first()
                    proj = verify_project_access(chosen["id"], user, db)
                    db.delete(proj)
                    db.commit()
                    if st.session_state.get("selected_project_id") == chosen["id"]:
                        st.session_state["selected_project_id"] = None
                        st.session_state["selected_run_id"] = None
                st.success(f"Deleted project #{chosen['id']}.")
                st.rerun()
            except Exception as exc:
                st.error(safe_error(exc))
