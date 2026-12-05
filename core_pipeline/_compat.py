"""Runtime compatibility shims for serverless deployments (e.g., Vercel)."""

from __future__ import annotations

import importlib
import os
import pkgutil
import sys


def install_lazy_loader_stub_fallback() -> None:
    """Fallback for lazy_loader.attach_stub when deployment bundlers strip .pyi stub files."""
    try:
        import lazy_loader
    except ImportError:
        return

    orig_attach_stub = lazy_loader.attach_stub
    if getattr(orig_attach_stub, "_cadastral_stub_safe", False):
        return

    def _safe_attach_stub(package_name: str, filename: str):
        stubfile = filename if filename.endswith("i") else f"{os.path.splitext(filename)[0]}.pyi"
        if os.path.exists(stubfile):
            return orig_attach_stub(package_name, filename)

        pkg_dir = os.path.dirname(filename)
        submods = sorted(
            name
            for _, name, _ in pkgutil.iter_modules([pkg_dir])
            if not name.startswith("test") and name not in {"conftest", "setup"}
        )
        mod_cache: dict[str, object] = {}

        def __getattr__(name: str):
            pkg = sys.modules[package_name]
            if name in submods:
                mod = importlib.import_module(f"{package_name}.{name}")
                setattr(pkg, name, mod)
                return mod
            for sub in submods:
                mod = mod_cache.get(sub)
                if mod is None:
                    try:
                        mod = importlib.import_module(f"{package_name}.{sub}")
                    except Exception:
                        continue
                    mod_cache[sub] = mod
                exported = getattr(mod, "__all__", None)
                if exported is not None and name in exported and hasattr(mod, name):
                    val = getattr(mod, name)
                    setattr(pkg, name, val)
                    return val
            for mod in list(mod_cache.values()):
                if hasattr(mod, name):
                    val = getattr(mod, name)
                    setattr(pkg, name, val)
                    return val
            raise AttributeError(f"module {package_name!r} has no attribute {name!r}")

        def __dir__():
            return list(submods)

        return __getattr__, __dir__, list(submods)

    _safe_attach_stub._cadastral_stub_safe = True  # type: ignore[attr-defined]
    lazy_loader.attach_stub = _safe_attach_stub
