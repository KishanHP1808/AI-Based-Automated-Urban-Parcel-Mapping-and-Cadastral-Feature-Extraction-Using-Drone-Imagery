"""Root ASGI entrypoint exporting FastAPI `app` for Vercel Services and ASGI runners."""

from core_pipeline._compat import install_lazy_loader_stub_fallback

install_lazy_loader_stub_fallback()

from backend.main import app

__all__ = ["app"]
