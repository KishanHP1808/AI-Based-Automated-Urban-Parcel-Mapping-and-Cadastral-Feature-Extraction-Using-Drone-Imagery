# Deployment Guide & Zero-Lag Production Options

This project combines a **React + Vite + Leaflet/MapLibre/OpenLayers SPA** with a **FastAPI + GDAL/Rasterio/GeoPandas + PyTorch/SAM + OpenCV** geospatial AI backend. Because UAV orthophoto segmentation uses significant RAM and CPU/GPU, choosing the right deployment option prevents lag, OOM crashes, and slow map pans.

---

## Why Performance & Lag Happen (Already Fixed in Code)
1. **CPU PyTorch Docker Builds:** Both [Dockerfile](../Dockerfile) and [docker/Dockerfile.backend](../docker/Dockerfile.backend) install CPU-only PyTorch wheels (`https://download.pytorch.org/whl/cpu`), saving ~3–4 GB of CUDA bloat and slashing container startup time.
2. **Code-Split Lazy Frontend:** Heavy mapping/chart bundles (`maplibre-gl`, `leaflet`, `ol`, `recharts`) load on demand per route/tab instead of blocking the initial screen with a 2.8+ MB bundle (~92% smaller initial JS load).
3. **Zero-Re-Render Map Tracking & GPU Yielding:** Cursor coordinate readouts update directly via `requestAnimationFrame` DOM refs, and the ambient WebGL Earth shader caps frame rate on workspace views and pauses automatically while using the Map Workspace.
4. **GZip + Immutable Asset Caching + Bounded AI Queue:** FastAPI (`GZipMiddleware`) and Nginx compress GeoJSON map payloads (~80% smaller), browser `/assets/*` bundles cache for 1 year, SQLite enables WAL + 5 s busy timeout, and `PIPELINE_MAX_WORKERS=1` prevents concurrent GeoTIFF jobs from crashing container memory.

---

## Deployment Options Ranked for Lag-Free Performance

| Option | Lag Risk | Monthly Cost | Best For | Config Included |
| --- | --- | --- | --- | --- |
| **1. Always-On VPS + Docker Compose** (Hetzner CX22 / DigitalOcean / **Oracle Always Free ARM 24 GB RAM**) | **Lowest (No Cold Starts)** | Free (Oracle ARM) or ~\$5–7/mo | Fast local NVMe disk, PostGIS + Nginx + Backend together, zero cold start | [docker-compose.yml](../docker-compose.yml) |
| **2. Google Cloud Run (2–4 GB RAM) or Multi-Service Vercel** | **Low** (with `min-instances=1` or Fluid Compute) | Pay-per-use | Autoscaling HTTPS, unified Vite + FastAPI multi-service deploy | [Dockerfile](../Dockerfile), [vercel.json](../vercel.json) |
| **3. Railway / Fly.io (2 GB+ RAM + Volume)** | **Low** | ~\$5–15/mo | Easiest 1-click GitHub push deploy with persistent `/app/data` | [railway.toml](../railway.toml), [Dockerfile](../Dockerfile) |
| **4. Render Standard Plan (2 GB RAM + Disk)** | **Low** | Starter paid tier | Built-in Blueprint auto-deploy (`render.yaml`) | [render.yaml](../render.yaml) |
| **5. Split Frontend CDN (Vercel/Cloudflare Pages) + GPU/CPU Backend (VM / Colab / RunPod)** | **Lowest UI Lag Worldwide** | Free CDN + backend cost | Fastest UI/map tile delivery worldwide while running heavy SAM ViT-B inference on GPU | [vercel.json](../vercel.json) |

> [!WARNING]
> **Avoid 512 MB Free-Tier Containers for Geospatial/AI Backends:** Free 512 MB tiers (e.g., Render Free or tiny 256 MB dynos) sleep after inactivity (30–60 s cold-start lag) and will run out of memory when Rasterio + Scikit-Image + PyTorch load orthophotos. Always allocate **at least 2 GB RAM (4 GB recommended)** for the backend container.

---

## Option A: Easiest Single-Container Deploy (Render / Railway / Cloud Run / Fly.io)

The root [Dockerfile](../Dockerfile) builds `frontend/dist` and serves the complete app + API from FastAPI on `$PORT`:

```bash
# Test locally first:
docker build -t urban-cadastral-ai:prod .
docker run --rm -p 8000:8000 \
  -e SECRET_KEY="replace-with-a-random-64-char-secret-key" \
  -e MAPTILER_API_KEY="your-key-if-using-maptiler" \
  urban-cadastral-ai:prod
```

Open `http://localhost:8000`.

### Required Production Environment Variables
- `APP_ENV=production`
- `DEBUG=false`
- `SECRET_KEY` — long random string (32+ chars)
- `DATABASE_URL` — defaults inside single container to `sqlite:////app/data/cadastral.db` (mount persistent disk at `/app/data`), OR set any `postgres://...` / `postgresql://...` PostGIS connection string (auto-normalized to `postgresql+psycopg://`)
- `PIPELINE_MAX_WORKERS=1` (set to `2` on 8+ GB RAM machines)
- **Optional External Keys (server-side only):** `MAPTILER_API_KEY`, `HF_TOKEN`, `ROBOFLOW_API_KEY`, `FIREBASE_ENABLED=true` + `FIREBASE_*`

> [!NOTE]
> **PostgreSQL + PostGIS Requirement:** If you connect an external PostgreSQL database instead of the built-in WAL SQLite file database, ensure PostGIS is installed (`docker-compose.yml` uses `postgis/postgis:15-3.4`; Supabase and Neon also include PostGIS).

---

## Option B: Full Stack Docker Compose (PostgreSQL 15 + PostGIS + FastAPI + Nginx)

Best for VPS (Hetzner / DigitalOcean / AWS EC2 / Oracle Cloud):

```bash
cp .env.example .env
# Edit .env: set strong SECRET_KEY, POSTGRES_PASSWORD, and optional API keys
docker compose up -d --build
```

- Nginx serves gzip-compressed frontend assets with `immutable` browser caching at port `3000` (put Cloudflare, Caddy, or Nginx TLS in front on ports `80`/`443`).
- `backend` waits on healthy PostGIS (`pg_isready`), and `frontend` waits on healthy `backend` (`/health`).

---

## Option C: Vercel Multi-Service Deploy (`vercel.json` Services Mode)

The root [vercel.json](../vercel.json) configures **two services** under a single Vercel project and shared domain:
- `frontend` (`root: "frontend"`, `framework: "vite"`): Public SPA served at `/(.*)` with immutable asset caching and `no-cache` for `sw.js`/`index.html`.
- `app` (`root: "."`, `framework: "fastapi"`, `entrypoint: "main.py"`): FastAPI backend publicly reachable at `/api/(.*)`, `/health`, and `/health/(.*)`.

---

## Option D: Pure Python Streamlit Workbench (`streamlit run app.py` / Streamlit Cloud)

To run or host the complete platform in **100% pure Python** without Node.js/TypeScript:

```bash
cd urban-cadastral-ai
streamlit run app.py
```

For **Streamlit Community Cloud** or a Docker/VPS host:
- Set the **Main file path** to `urban-cadastral-ai/app.py`.
- Dependency file: `urban-cadastral-ai/requirements.txt` (includes `streamlit>=1.68.0` and `streamlit-folium>=0.28.1`).
- Keep `SECRET_KEY`, `DATABASE_URL`, `NVIDIA_API_KEY`, `GOOGLE_MAPS_API_KEY`, `GEOAPIFY_API_KEY`, `MAPTILER_API_KEY`, `HF_TOKEN`, and `ROBOFLOW_API_KEY` inside your environment variables or `.env` (never inside `.streamlit/config.toml` or source files).

Test locally with:
```bash
cd urban-cadastral-ai
vercel dev
```

For production on Vercel, set `SECRET_KEY` and an external PostGIS database URL (`DATABASE_URL`, e.g., Neon or Supabase PostGIS) plus optional server-side keys (`MAPTILER_API_KEY`, `HF_TOKEN`, `ROBOFLOW_API_KEY`, `FIREBASE_*`). Because `requirements.txt` includes PyTorch + GDAL/Rasterio, ensure **Vercel Fluid Compute / Large Functions** (`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`) is enabled, or deploy heavy GPU/Docker inference via Options A/B above with `VITE_API_BASE_URL=https://your-backend-domain.com/api`.

---

## Pre-Deploy Verification Command

Run before deploying (and optionally pass your live URL after deploying):

```bash
python scripts/verify_deploy.py
python scripts/verify_deploy.py --live-url https://your-domain.com
```
