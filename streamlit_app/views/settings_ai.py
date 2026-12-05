"""Server-Side Masked Integrations Status, HuggingFace Model Loader, and NVIDIA NIM Assistant."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from backend.db.models import ProcessingRun
from backend.services.integrations_service import analyze_with_nvidia_nim, download_hf_model_weights
from backend.settings import settings
from core_pipeline.config import detect_hardware

from ..helpers import get_db_session, get_integrations_map, run_async, safe_error


def render_settings_ai() -> None:
    """Display masked integration configuration status and invoke NVIDIA NIM assistant."""
    st.subheader("Server-Side Integrations & NVIDIA NIM Cadastral Assistant")
    st.info(
        "Security Guarantee: All API credentials (NVIDIA NIM, Google Maps / Places, Geoapify, MapTiler, "
        "HuggingFace, Roboflow, Firebase) stay exclusively inside `.env` on the server and are never exposed."
    )

    col_stat, col_btn = st.columns([3, 1])
    live_probe = False
    if col_btn.button("Validate Live Keys", type="primary", use_container_width=True):
        live_probe = True

    with st.spinner("Checking server-side integrations..." if live_probe else "Reading configuration status..."):
        status_map = get_integrations_map(live=live_probe)

    rows = []
    for svc_key, info in status_map.items():
        rows.append(
            {
                "Service": info.get("name") or svc_key,
                "Configured": "Yes" if info.get("configured") else "No",
                "Masked Credential": info.get("masked_key") or ("••••••••••••" if info.get("configured") else "-"),
                "Status / Details": str(info.get("message") or info.get("status") or ("Ready" if info.get("configured") else "Optional / Unconfigured")),
            }
        )
    col_stat.dataframe(rows, use_container_width=True, hide_index=True)

    st.markdown("---")
    c_nim, c_hf = st.columns([1.4, 1.0])

    with c_nim:
        st.markdown("#### NVIDIA NIM Cadastral Advisory Assistant")
        nim_cfg = status_map.get("nvidia", {})
        if not nim_cfg.get("configured"):
            st.warning("NVIDIA_API_KEY is not configured in `.env`.")
        else:
            run_id = st.session_state.get("selected_run_id")
            context_payload: Dict[str, Any] = {}
            if run_id:
                with get_db_session() as db:
                    r_obj = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
                    if r_obj:
                        context_payload = {
                            "run_id": r_obj.id,
                            "status": r_obj.status,
                            "execution_mode": r_obj.execution_mode,
                            "summary": r_obj.summary_json or {},
                        }

            prompt = st.text_area(
                "Ask about parcel mismatches, ICP/LSA alignment residuals, occluded bridges, or quality guardrails",
                value="Summarize the cadastral extraction quality and recommend human verification priorities for the active survey run.",
                height=110,
            )
            if st.button("Analyze with NVIDIA NIM", type="primary"):
                with st.spinner("Querying NVIDIA NIM..."):
                    try:
                        res = run_async(analyze_with_nvidia_nim(prompt=prompt, context=context_payload or None))
                        st.session_state["nim_last_reply"] = res
                    except Exception as exc:
                        st.error(safe_error(exc))

            if st.session_state.get("nim_last_reply"):
                rep = st.session_state["nim_last_reply"]
                st.caption(f"Model: `{rep.get('model', 'nvidia-nim')}`")
                st.markdown(rep.get("reply") or rep.get("analysis") or str(rep))

    with c_hf:
        st.markdown("#### Hardware & SAM Weights Manager")
        hw = detect_hardware(settings.SAM_CHECKPOINT_PATH)
        st.write(f"**Device:** `{hw.device}` | **SAM Checkpoint:** `{settings.SAM_CHECKPOINT_PATH}`")
        st.write(f"**Checkpoint Ready:** {'Yes' if hw.sam_checkpoint_exists else 'No (Classical Watershed Fallback Active)'}")

        if st.button("Download SAM ViT-B Checkpoint via HuggingFace", use_container_width=True):
            with st.spinner("Downloading SAM weights to local model store..."):
                try:
                    dl = download_hf_model_weights()
                    st.success("SAM weights download check finished.")
                    st.json(dl)
                except Exception as exc:
                    st.error(safe_error(exc))
