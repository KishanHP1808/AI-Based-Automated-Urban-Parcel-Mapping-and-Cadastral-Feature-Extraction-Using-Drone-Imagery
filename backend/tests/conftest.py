"""Pytest environment configuration ensuring isolated SQLite dev DB before backend imports."""

import os
import tempfile
from pathlib import Path

_tmp_root = Path(tempfile.mkdtemp(prefix="cadastral_pytest_"))
os.environ.setdefault("USE_SQLITE_DEV_FALLBACK", "true")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_tmp_root / 'pytest.db'}")
os.environ.setdefault("DATA_DIR", str(_tmp_root / "data"))
os.environ.setdefault("UPLOAD_DIR", str(_tmp_root / "data" / "uploads"))
os.environ.setdefault("OUTPUT_DIR", str(_tmp_root / "data" / "outputs"))
os.environ.setdefault("MODEL_DIR", str(_tmp_root / "data" / "models"))
