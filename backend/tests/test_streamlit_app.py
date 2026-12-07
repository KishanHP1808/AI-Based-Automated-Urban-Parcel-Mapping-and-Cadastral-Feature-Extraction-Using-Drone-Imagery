"""Tests for Pure Python Streamlit UI, non-Berlin default location, chart helpers, and workflow_service."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from streamlit_app.helpers import (
    DEFAULT_FALLBACK_LAT,
    DEFAULT_FALLBACK_LON,
    render_ablation_chart_png,
    render_feature_importance_chart_png,
    render_time_saved_chart_png,
)


def test_streamlit_auth_gate_and_quick_demo_signin():
    """Verify app.py renders login screen cleanly and Quick-Sign In opens Dashboard without secrets leaked."""
    app_path = Path(__file__).resolve().parents[2] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120)
    at.run()

    assert not at.exception
    # Quick-Sign In button is on the unauthenticated landing screen
    assert any("Quick-Sign In" in b.label for b in at.button)

    # Trigger quick sign-in as analyst@mitvtu.edu.in
    btn = next(b for b in at.button if "Quick-Sign In" in b.label)
    btn.click().run()
    assert not at.exception
    assert at.session_state["auth_user"]["email"] == "analyst@mitvtu.edu.in"

    # Switch through every workspace view and verify zero runtime exceptions or secret leaks
    for page_label in [
        "Projects & Study Areas",
        "Upload & GCP Georeferencing",
        "6-Stage Pipeline Runner",
        "Interactive Map & Location Explorer",
        "Review & Alignment Diagnostics",
        "Evaluation & Ablation",
        "Exports & Reports",
        "Settings & NVIDIA NIM Assistant",
    ]:
        nav = next(r for r in at.radio if r.key == "nav_page")
        nav.set_value(page_label).run()
        assert not at.exception, f"Exception on page {page_label}: {at.exception}"

        rendered_text = " ".join(
            [m.value for m in at.markdown]
            + [i.value for i in at.info]
            + [w.value for w in at.warning]
            + [c.value for c in at.caption]
        )
        assert "nvapi-" not in rendered_text
        assert "AIza" not in rendered_text
        assert "699b8a" not in rendered_text


def test_chart_renderers_produce_valid_png():
    """Ensure Matplotlib chart helpers generate non-empty valid PNG images."""
    ablation_png = render_ablation_chart_png(
        [
            {"label": "Classical Watershed", "metrics": {"mean_iou": 0.62, "boundary_f1": 0.59, "accuracy": 0.71}},
            {"label": "Full System (ICP+LSA+Occ)", "metrics": {"mean_iou": 0.87, "boundary_f1": 0.85, "accuracy": 0.91}},
        ]
    )
    assert ablation_png.startswith(b"\x89PNG\r\n\x1a\n")

    time_png = render_time_saved_chart_png(duration_sec=1.8, manual_baseline_sec=5760.0)
    assert time_png.startswith(b"\x89PNG\r\n\x1a\n")

    fi_png = render_feature_importance_chart_png({"exg_mean": 0.24, "compactness": 0.19, "rectangularity": 0.15})
    assert fi_png.startswith(b"\x89PNG\r\n\x1a\n")


def test_default_fallback_location_is_not_berlin():
    """Confirm default fallback location points to Karnataka survey area, never Berlin."""
    assert round(DEFAULT_FALLBACK_LAT, 2) != 52.52
    assert round(DEFAULT_FALLBACK_LON, 2) != 13.39
    assert abs(DEFAULT_FALLBACK_LAT - 12.3051) < 0.01
    assert abs(DEFAULT_FALLBACK_LON - 76.6553) < 0.01
