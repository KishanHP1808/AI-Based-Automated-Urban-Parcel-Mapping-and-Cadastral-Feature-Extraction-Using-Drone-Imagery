"""Pure Python Streamlit Web Application for Urban Cadastral AI.

Launch locally via:
    streamlit run app.py
from inside `urban-cadastral-ai/` (all API keys stay strictly server-side in `.env`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if Path.cwd() != BASE_DIR and (BASE_DIR / "backend").is_dir():
    os.chdir(BASE_DIR)

import streamlit as st

st.set_page_config(
    page_title="Urban Cadastral AI — Python GIS Workbench",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from backend.db.models import Project, User
from backend.services.auth_service import ensure_seed_user, hash_password, sync_or_get_local_user, verify_password
from backend.services.firebase_service import firebase_sign_in, firebase_sign_up, is_firebase_auth_configured
from backend.settings import settings
from streamlit_app.helpers import (
    get_db_session,
    init_backend_once,
    inject_theme_css,
    render_legal_banner,
    safe_error,
)

PAGES = [
    "Dashboard & Quick Demo",
    "Projects & Study Areas",
    "Upload & GCP Georeferencing",
    "6-Stage Pipeline Runner",
    "Interactive Map & Location Explorer",
    "Review & Alignment Diagnostics",
    "Evaluation & Ablation",
    "Exports & Reports",
    "Settings & NVIDIA NIM Assistant",
]


def _set_streamlit_session_user(user: User) -> None:
    """Persist the authenticated SQLAlchemy user summary in Streamlit session state."""
    st.session_state["auth_user"] = {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
    }


def _authenticate_via_firebase(db, email_norm: str, password: str) -> User | None:
    """Verify email/password via Firebase Identity Toolkit and sync into local SQLAlchemy."""
    try:
        fb = firebase_sign_in(email_norm, password)
        return sync_or_get_local_user(
            db, fb["email"], fb["full_name"], password_for_local_cache=password
        )
    except Exception:
        return None


def _authenticate_streamlit_credentials(db, email_norm: str, password: str) -> User | None:
    """Authenticate Streamlit sign-in using Firebase + local SQLite automatic bidirectional fallback."""
    local_user = db.query(User).filter(User.email == email_norm).first()
    if not local_user and email_norm == "analyst@mitvtu.edu.in":
        local_user = ensure_seed_user(db)

    local_valid = bool(local_user and verify_password(password, local_user.hashed_password))
    if settings.FIREBASE_ENABLED and is_firebase_auth_configured():
        return _authenticate_via_firebase(db, email_norm, password) or (local_user if local_valid else None)
    if local_valid:
        return local_user
    if is_firebase_auth_configured():
        return _authenticate_via_firebase(db, email_norm, password)
    return None


def _render_auth_gate() -> None:
    """Render sign-in / registration screen backed directly by SQLAlchemy User records."""
    st.markdown(
        """
        <div class="cadastral-hero">
            <h2>Urban Cadastral AI — Pure Python Workbench</h2>
            <p>UAV Orthophoto Segmentation, Occlusion Inference, ICP/LSA Alignment &amp; QGIS Export</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_legal_banner()

    tab_in, tab_reg = st.tabs(["Sign In", "Register Analyst Account"])
    with tab_in:
        c_form, c_hint = st.columns([1.4, 1.0])
        with c_hint:
            st.info(
                "**Seeded Dev Analyst Credentials**\n\n"
                "- Email: `analyst@mitvtu.edu.in`\n"
                "- Password: `cadastral2026`\n\n"
                "All imagery processing and API integrations execute locally in Python."
            )
            if st.button("Quick-Sign In as Demo Analyst", type="primary", use_container_width=True):
                with get_db_session() as db:
                    u = db.query(User).filter(User.email == "analyst@mitvtu.edu.in").first() or ensure_seed_user(db)
                    if u:
                        _set_streamlit_session_user(u)
                        st.rerun()
        with c_form:
            with st.form("login_form"):
                email = st.text_input("Email", value="analyst@mitvtu.edu.in")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                if st.form_submit_button("Sign In"):
                    try:
                        with get_db_session() as db:
                            authed_user = _authenticate_streamlit_credentials(
                                db, email.strip().lower(), password
                            )
                            if not authed_user:
                                st.error("Invalid email or password.")
                            else:
                                _set_streamlit_session_user(authed_user)
                                st.rerun()
                    except Exception as exc:
                        st.error(safe_error(exc))

    with tab_reg:
        with st.form("register_form"):
            r_name = st.text_input("Full Name")
            r_email = st.text_input("Email Address")
            r_pw = st.text_input("Password (min 6 chars)", type="password")
            if st.form_submit_button("Create Analyst Account"):
                if len(r_pw) < 6 or "@" not in r_email or not r_name.strip():
                    st.warning("Provide valid full name, email, and 6+ character password.")
                else:
                    try:
                        r_email_norm = r_email.strip().lower()
                        with get_db_session() as db:
                            if settings.FIREBASE_ENABLED and is_firebase_auth_configured():
                                fb = firebase_sign_up(r_email_norm, r_pw, r_name.strip())
                                u = sync_or_get_local_user(
                                    db, fb["email"], fb["full_name"], password_for_local_cache=r_pw
                                )
                            else:
                                existing = db.query(User).filter(User.email == r_email_norm).first()
                                if existing:
                                    st.error("Account with this email already exists.")
                                    u = None
                                else:
                                    u = User(
                                        email=r_email_norm,
                                        full_name=r_name.strip(),
                                        hashed_password=hash_password(r_pw),
                                        role="analyst",
                                    )
                                    db.add(u)
                                    db.commit()
                                    db.refresh(u)
                            if u is not None:
                                _set_streamlit_session_user(u)
                                st.success("Account created and signed in.")
                                st.rerun()
                    except Exception as exc:
                        st.error(safe_error(exc))


def main() -> None:
    """Bootstrap backend DB/directories and dispatch Streamlit multi-page workspace."""
    inject_theme_css()
    init_backend_once()

    auth_user = st.session_state.get("auth_user")
    if not auth_user:
        _render_auth_gate()
        return

    with st.sidebar:
        st.markdown("### Urban Cadastral AI")
        st.caption(f"Signed in as **{auth_user['full_name']}** (`{auth_user['role']}`)")

        with get_db_session() as db:
            q = db.query(Project)
            if auth_user["role"] != "admin":
                q = q.filter(Project.owner_id == auth_user["id"])
            active_proj = q.filter(Project.id == st.session_state.get("selected_project_id")).first()
            if not active_proj:
                active_proj = q.order_by(Project.updated_at.desc()).first()
                if active_proj:
                    st.session_state["selected_project_id"] = active_proj.id

        active_page = st.radio("Workspace Module", PAGES, key="nav_page")

        st.markdown("---")
        if st.session_state.get("selected_project_id"):
            st.caption(f"Active Project: **#{st.session_state['selected_project_id']}**")
        if st.session_state.get("selected_run_id"):
            st.caption(f"Active Run: **#{st.session_state['selected_run_id']}**")

        if st.button("Sign Out", use_container_width=True):
            for k in ["auth_user", "selected_project_id", "selected_run_id"]:
                st.session_state.pop(k, None)
            st.rerun()

    st.markdown(
        """
        <div class="cadastral-hero">
            <h2>Automated Urban Parcel Mapping &amp; Cadastral Feature Extraction</h2>
            <p>Pure Python GeoAI Engine (PyTorch / SAM / Random Forest / ICP + Hierarchical LSA / Folium)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_legal_banner()

    uid = int(auth_user["id"])
    urole = str(auth_user["role"])

    if active_page == PAGES[0]:
        from streamlit_app.views.dashboard import render_dashboard

        render_dashboard(uid, urole)
    elif active_page == PAGES[1]:
        from streamlit_app.views.projects import render_projects

        render_projects(uid, urole)
    elif active_page == PAGES[2]:
        from streamlit_app.views.upload_gcp import render_upload_gcp

        render_upload_gcp(uid, urole)
    elif active_page == PAGES[3]:
        from streamlit_app.views.pipeline_runner import render_pipeline_runner

        render_pipeline_runner(uid, urole)
    elif active_page == PAGES[4]:
        from streamlit_app.views.map_workspace import render_map_workspace

        render_map_workspace(uid, urole)
    elif active_page == PAGES[5]:
        from streamlit_app.views.review_alignment import render_review_alignment

        render_review_alignment(uid, urole)
    elif active_page == PAGES[6]:
        from streamlit_app.views.evaluation_ablation import render_evaluation_ablation

        render_evaluation_ablation(uid, urole)
    elif active_page == PAGES[7]:
        from streamlit_app.views.exports_reports import render_exports_reports

        render_exports_reports(uid, urole)
    elif active_page == PAGES[8]:
        from streamlit_app.views.settings_ai import render_settings_ai

        render_settings_ai()


if __name__ == "__main__":
    main()
