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
| **2. Google Cloud Run (2–4 GB RAM) + Vercel/Cloudflare Pages or Single Container** | **Low** (with `min-instances=1`) | Pay-per-use | Autoscaling HTTPS, fast CPU burst during pipeline runs | [Dockerfile](../Dockerfile), [frontend/vercel.json](../frontend/vercel.json) |
| **3. Railway / Fly.io (2 GB+ RAM + Volume)** | **Low** | ~\$5–15/mo | Easiest 1-click GitHub push deploy with persistent `/app/data` | [railway.toml](../railway.toml), [Dockerfile](../Dockerfile) |
| **4. Render Standard Plan (2 GB RAM + Disk)** | **Low** | Starter paid tier | Built-in Blueprint auto-deploy (`render.yaml`) | [render.yaml](../render.yaml) |
| **5. Split Frontend CDN (Vercel/Cloudflare Pages) + GPU/CPU Backend (VM / Colab / RunPod)** | **Lowest UI Lag Worldwide** | Free CDN + backend cost | Fastest UI/map tile delivery worldwide while running heavy SAM ViT-B inference on GPU | [frontend/vercel.json](../frontend/vercel.json) |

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

## Option C: Zero-Lag Global CDN Frontend (Vercel) + Separate Backend API

1. Deploy backend using [docker/Dockerfile.backend](../docker/Dockerfile.backend) (set `SERVE_FRONTEND_DIST=false`).
2. Set backend `CORS_ORIGINS` (or `CORS_ORIGIN_REGEX`, e.g., `^https://.*\.vercel\.app$`) to your Vercel domain.
3. Deploy `frontend/` to Vercel (uses [frontend/vercel.json](../frontend/vercel.json)) with environment variable:
   - `VITE_API_BASE_URL=https://your-backend-domain.com/api`

**Never** place `MAPTILER_API_KEY` or `FIREBASE_WEB_API_KEY` in Vercel environment variables — the backend proxies MapTiler tiles and handles Firebase auth securely.

---

## Pre-Deploy Verification Command

Run before deploying (and optionally pass your live URL after deploying):

```bash
python scripts/verify_deploy.py
python scripts/verify_deploy.py --live-url https://your-domain.com
```
