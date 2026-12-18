"""Prepare 3,000 non-leaking 512x512 drone/aerial image-mask pairs mapped to LAND_CLASSES.

Sources (requires Kaggle API credentials via KAGGLE_API_TOKEN or ~/.kaggle/access_token):
  - bulentsiyah/semantic-drone-dataset (400 nadir drone images, 6000x4000)
  - humansintheloop/semantic-segmentation-of-aerial-imagery (72 Dubai aerial tiles)

Usage:
    python scripts/prepare_drone_3k.py --raw-dir ./data/raw_datasets --out ./data/dataset_3k
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_pipeline.classification import LAND_CLASSES

# Semantic Drone (0..23 from class_dict_seg.csv) -> core_pipeline.classification.LAND_CLASSES index
DRONE_LUT = np.array(
    [
        7,  # 0 unlabeled -> unknown
        1,  # 1 paved-area -> road
        3,  # 2 dirt -> open_land
        4,  # 3 grass -> vegetation
        3,  # 4 gravel -> open_land
        6,  # 5 water -> water
        3,  # 6 rocks -> open_land
        6,  # 7 pool -> water
        4,  # 8 vegetation -> vegetation
        0,  # 9 roof -> building
        2,  # 10 wall -> wall_fence
        0,  # 11 window -> building
        0,  # 12 door -> building
        2,  # 13 fence -> wall_fence
        2,  # 14 fence-pole -> wall_fence
        7,  # 15 person -> unknown
        7,  # 16 dog -> unknown
        7,  # 17 car -> unknown
        7,  # 18 bicycle -> unknown
        5,  # 19 tree -> tree_canopy
        5,  # 20 bald-tree -> tree_canopy
        7,  # 21 ar-marker -> unknown
        7,  # 22 obstacle -> unknown
        7,  # 23 conflicting -> unknown
    ],
    dtype=np.uint8,
)

# Verified pixel RGB palette in Dubai Aerial masks -> LAND_CLASSES index
DUBAI_PALETTE = np.array(
    [
        [60, 16, 152],    # Building -> 0
        [110, 193, 228],  # Road -> 1
        [132, 41, 246],   # Land -> 3 (open_land)
        [254, 221, 58],   # Vegetation -> 4
        [226, 169, 41],   # Water -> 6
        [155, 155, 155],  # Unlabeled -> 7
    ],
    dtype=np.int32,
)
DUBAI_CLS = np.array([0, 1, 3, 4, 6, 7], dtype=np.uint8)


def map_dubai_mask(rgb_mask: np.ndarray) -> np.ndarray:
    """Map an RGB Dubai mask image to LAND_CLASSES label indices."""
    flat = rgb_mask.reshape(-1, 3).astype(np.int32)
    dists = np.sum((flat[:, None, :] - DUBAI_PALETTE[None, :, :]) ** 2, axis=2)
    return DUBAI_CLS[np.argmin(dists, axis=1)].reshape(rgb_mask.shape[:2])


def download_kaggle_datasets(raw_dir: Path) -> Tuple[Path, Path]:
    """Download Semantic Drone and Dubai Aerial datasets using KaggleApi."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    drone_dir = raw_dir / "semantic_drone"
    dubai_dir = raw_dir / "dubai_aerial"
    drone_dir.mkdir(parents=True, exist_ok=True)
    dubai_dir.mkdir(parents=True, exist_ok=True)

    if not any(dubai_dir.rglob("*.jpg")):
        print("Downloading Dubai Aerial dataset...", flush=True)
        api.dataset_download_files(
            "humansintheloop/semantic-segmentation-of-aerial-imagery",
            path=str(dubai_dir),
            unzip=True,
            quiet=False,
        )

    if not any(drone_dir.rglob("*.jpg")):
        print("Downloading Semantic Drone dataset...", flush=True)
        api.dataset_download_files(
            "bulentsiyah/semantic-drone-dataset",
            path=str(drone_dir),
            unzip=True,
            quiet=False,
        )
    return drone_dir, dubai_dir


def _collect_drone_tiles(
    pairs: List[Tuple[Path, Path]], target_count: int, split_name: str, rng: random.Random
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    candidates: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for idx, (img_p, lbl_p) in enumerate(pairs):
        im = cv2.imread(str(img_p))
        lb = cv2.imread(str(lbl_p), cv2.IMREAD_UNCHANGED)
        if im is None or lb is None:
            continue
        lb_mapped = DRONE_LUT[np.clip(lb, 0, len(DRONE_LUT) - 1)]
        h, w = im.shape[:2]

        ov_im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
        ov_mk = cv2.resize(lb_mapped, (512, 512), interpolation=cv2.INTER_NEAREST)
        if float(np.mean(ov_mk == 7)) < 0.70:
            candidates.append((f"drone_ov_{img_p.stem}", ov_im, ov_mk))

        tile_coords = []
        for y in range(0, h - 1024 + 1, 1280):
            for x in range(0, w - 1024 + 1, 1280):
                y1, x1 = min(y + 1280, h), min(x + 1280, w)
                if (y1 - y) >= 1024 and (x1 - x) >= 1024:
                    tile_coords.append((y, x, y1, x1))
        rng.shuffle(tile_coords)
        for y0, x0, y1, x1 in tile_coords[:8]:
            crop_mk = lb_mapped[y0:y1, x0:x1]
            if float(np.mean(crop_mk == 7)) < 0.65 and len(np.unique(crop_mk)) >= 2:
                t_im = cv2.resize(im[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_AREA)
                t_mk = cv2.resize(crop_mk, (512, 512), interpolation=cv2.INTER_NEAREST)
                candidates.append((f"drone_{img_p.stem}_{y0}_{x0}", t_im, t_mk))

        if (idx + 1) % 50 == 0 or (idx + 1) == len(pairs):
            print(f"[drone {split_name}] {idx + 1}/{len(pairs)} source imgs -> {len(candidates)} tiles", flush=True)

    rng.shuffle(candidates)
    return candidates[:target_count]


def _collect_dubai_tiles(
    pairs: List[Tuple[Path, Path]], target_count: int, split_name: str, rng: random.Random
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    candidates: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for idx, (img_p, msk_p) in enumerate(pairs):
        im = cv2.imread(str(img_p))
        mk_bgr = cv2.imread(str(msk_p))
        if im is None or mk_bgr is None:
            continue
        mk = map_dubai_mask(cv2.cvtColor(mk_bgr, cv2.COLOR_BGR2RGB))
        h, w = im.shape[:2]

        ov_im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
        ov_mk = cv2.resize(mk, (512, 512), interpolation=cv2.INTER_NEAREST)
        if float(np.mean(ov_mk == 7)) < 0.70:
            candidates.append((f"dubai_ov_{idx:03d}_{img_p.stem}", ov_im, ov_mk))

        if h >= 512 and w >= 512:
            for y in range(0, h - 512 + 1, 256):
                for x in range(0, w - 512 + 1, 256):
                    cm = mk[y : y + 512, x : x + 512]
                    if float(np.mean(cm == 7)) < 0.65:
                        candidates.append((f"dubai_{idx:03d}_{y}_{x}", im[y : y + 512, x : x + 512], cm))

    rng.shuffle(candidates)
    chosen = list(candidates[:target_count])
    aug_idx = 0
    while len(chosen) < target_count and candidates:
        nm, cim, cmk = candidates[aug_idx % len(candidates)]
        mode = (aug_idx // len(candidates)) % 3
        if mode == 0:
            im2, mk2 = cv2.flip(cim, 1), cv2.flip(cmk, 1)
        elif mode == 1:
            im2, mk2 = cv2.flip(cim, 0), cv2.flip(cmk, 0)
        else:
            im2, mk2 = cv2.rotate(cim, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(cmk, cv2.ROTATE_90_CLOCKWISE)
        chosen.append((f"{nm}_aug{aug_idx}", im2, mk2))
        aug_idx += 1

    print(f"[dubai {split_name}] {len(chosen)} tiles selected", flush=True)
    return chosen


def prepare_dataset(
    raw_dir: Path,
    out_root: Path,
    seed: int = 42,
    cleanup_raw: bool = False,
) -> Dict[str, object]:
    """Download datasets (if missing) and build 3,000 non-leaking 512x512 patches."""
    rng = random.Random(seed)
    t0 = time.time()
    drone_dir, dubai_dir = download_kaggle_datasets(raw_dir)

    for split in ("train", "val", "test"):
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "masks").mkdir(parents=True, exist_ok=True)

    drone_root = drone_dir / "dataset" / "semantic_drone_dataset"
    drone_imgs = sorted((drone_root / "original_images").glob("*.jpg"))
    drone_lbls = {p.stem: p for p in (drone_root / "label_images_semantic").glob("*.png")}
    drone_pairs = [(p, drone_lbls[p.stem]) for p in drone_imgs if p.stem in drone_lbls]
    rng.shuffle(drone_pairs)

    dubai_root = dubai_dir / "Semantic segmentation dataset"
    dubai_pairs: List[Tuple[Path, Path]] = []
    for tile_dir in sorted(dubai_root.glob("Tile *")):
        imgs = {p.stem: p for p in (tile_dir / "images").glob("*")}
        msks = {p.stem: p for p in (tile_dir / "masks").glob("*")}
        for k, ip in sorted(imgs.items()):
            if k in msks:
                dubai_pairs.append((ip, msks[k]))
    rng.shuffle(dubai_pairs)

    splits_cfg = {
        "train": (drone_pairs[:280], 1820, dubai_pairs[:50], 280),
        "val": (drone_pairs[280:340], 390, dubai_pairs[50:61], 60),
        "test": (drone_pairs[340:400], 390, dubai_pairs[61:72], 60),
    }

    summary: Dict[str, int] = {}
    counts = np.zeros(len(LAND_CLASSES), dtype=np.int64)

    for split_name, (dp, d_n, dup, du_n) in splits_cfg.items():
        tiles = _collect_drone_tiles(dp, d_n, split_name, rng) + _collect_dubai_tiles(dup, du_n, split_name, rng)
        rng.shuffle(tiles)
        for name, im, mk in tiles:
            cv2.imwrite(str(out_root / split_name / "images" / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out_root / split_name / "masks" / f"{name}.png"), mk)
            vals, cnts = np.unique(mk, return_counts=True)
            for v, c in zip(vals, cnts):
                if 0 <= v < len(LAND_CLASSES):
                    counts[int(v)] += int(c)
        summary[split_name] = len(tiles)

    if cleanup_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)

    total_px = int(counts.sum())
    manifest = {
        "total_images": sum(summary.values()),
        "splits": summary,
        "class_pixel_pct": {
            LAND_CLASSES[i]: round(float(counts[i]) / max(total_px, 1) * 100.0, 2)
            for i in range(len(LAND_CLASSES))
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 3,000 512x512 drone/aerial training patches.")
    parser.add_argument("--raw-dir", default="./data/raw_datasets", help="Directory for raw Kaggle downloads")
    parser.add_argument("--out", default="./data/dataset_3k", help="Output directory for prepared patches")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--cleanup-raw", action="store_true", help="Delete raw downloads after tiling")
    args = parser.parse_args()

    manifest = prepare_dataset(
        raw_dir=Path(args.raw_dir),
        out_root=Path(args.out),
        seed=args.seed,
        cleanup_raw=args.cleanup_raw,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
