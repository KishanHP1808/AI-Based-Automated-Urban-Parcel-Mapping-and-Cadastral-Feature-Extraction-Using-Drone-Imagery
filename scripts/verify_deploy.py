"""Pre-deployment & live smoke-test verifier for Urban Cadastral AI.

Usage:
    python scripts/verify_deploy.py
    python scripts/verify_deploy.py --live-url https://your-deployed-app.example.com
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_local_readiness() -> list[str]:
    issues: list[str] = []

    required_files = [
        ROOT / "main.py",
        ROOT / "vercel.json",
        ROOT / ".vercelignore",
        ROOT / "Dockerfile",
        ROOT / ".dockerignore",
        ROOT / "docker-compose.yml",
        ROOT / "docker" / "Dockerfile.backend",
        ROOT / "docker" / "Dockerfile.frontend",
        ROOT / "docker" / "nginx.conf",
        ROOT / "render.yaml",
        ROOT / "railway.toml",
        ROOT / "documentation" / "DEPLOYMENT_GUIDE.md",
    ]
    for path in required_files:
        if not path.is_file():
            issues.append(f"Missing deployment file: {path.relative_to(ROOT)}")

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "data/"):
        if pattern not in gitignore:
            issues.append(f".gitignore missing pattern: {pattern}")

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8") if (ROOT / ".dockerignore").is_file() else ""
    for pattern in (".env", ".venv", "frontend/node_modules"):
        if pattern not in dockerignore:
            issues.append(f".dockerignore missing exclusion: {pattern}")

    dist_dir = ROOT / "frontend" / "dist"
    if not (dist_dir / "index.html").is_file():
        issues.append("frontend/dist/index.html is missing — run `cd frontend && npm run build`.")
    else:
        for f in dist_dir.rglob("*"):
            if f.is_file() and f.suffix in {".js", ".css", ".html", ".json"}:
                txt = f.read_text(encoding="utf-8", errors="ignore")
                if "api.maptiler.com" in txt or "VITE_MAPTILER_API_KEY" in txt:
                    issues.append(f"Secret/direct MapTiler reference found in built asset: {f}")
                if re.search(r"AIza[0-9A-Za-z\-_]{20,}", txt):
                    issues.append(f"Potential Firebase API key pattern in built asset: {f}")

    return issues


def check_live_endpoint(base_url: str) -> list[str]:
    import httpx

    issues: list[str] = []
    base = base_url.rstrip("/")
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            for path in ("/health", "/health/ready", "/api/auth/config", "/"):
                resp = client.get(f"{base}{path}")
                if resp.status_code != 200:
                    issues.append(f"GET {path} returned HTTP {resp.status_code}")
                else:
                    print(f"[OK] GET {path} -> {resp.status_code}")
    except Exception as exc:
        issues.append(f"Live endpoint unreachable ({base}): {exc}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Urban Cadastral AI deployment readiness.")
    parser.add_argument("--live-url", help="Optional live deployed URL to smoke-test.")
    args = parser.parse_args()

    issues = check_local_readiness()
    if args.live_url:
        issues.extend(check_live_endpoint(args.live_url))

    if issues:
        print("Deployment checks FAILED:")
        for item in issues:
            print(f" - {item}")
        return 1

    print("All deployment readiness checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
