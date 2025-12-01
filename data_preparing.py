#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Chuẩn bị dữ liệu WildfireSpreadTS cho huấn luyện Ft-Transformer (sampling pixel) - THEO CỤM.

Khác với bản random split trước:
- Không random train/val/test nữa.
- Mỗi event (year, fire_id) được gán:
    + split      : train / val / test
    + cluster_id : chỉ số cụm địa hình (K-means)
  từ file event_split_csv (đã sinh ra ở bước Data Understanding + Clustering).

File event_split_csv được chỉ định trong:
    outputs/data_visual/data_understanding_wildfirets.json
    -> key: ["cluster_train_test_split"]["event_split_csv"]

Quy trình:

1) Đọc toàn bộ scene (.tif) trong WildfireSpreadTS:
   - year / fire_id / date / path

2) Join với event_split_csv để lấy:
   - split  (train / val / test)
   - cluster_id

3) Với mỗi scene:
   - Đọc band "active_fire" để biết pixel cháy (pos) / không cháy (neg).
   - Nếu có cháy:
       + Giữ toàn bộ pixel cháy (pos).
       + Lấy pixel không cháy (neg) sao cho tỉ lệ neg:pos ~ NEG_PER_POS : 1.
       + Trong neg_keep:
           * 50% neg nằm vùng lân cận quanh các pixel cháy (bán kính NEAR_RADIUS).
           * 50% neg còn lại random trên phần còn lại của bản đồ.
   - Nếu không cháy:
       + pos_keep = 0
       + neg_keep = min(total_neg, NOFIRE_NEG_SAMPLES)

4) Đầu ra:

   a) Bảng cell-level theo split (chỉ chứa các pixel đã sample):
      - csv/train_cells.csv
      - csv/val_cells.csv
      - csv/test_cells.csv

   b) Scene inventory (có thêm cluster_id):
      - csv/scene_inventory.csv

   c) Mảng numpy theo split (thứ tự dòng KHỚP với *_cells.csv):
      - npy/features_train.npy   (shape: [N_train, C_feat])
      - npy/target_train.npy     (shape: [N_train])
      - npy/features_val.npy
      - npy/target_val.npy
      - npy/features_test.npy
      - npy/target_test.npy

   d) Patch index theo split (dựa trên full raster, KHÔNG phụ thuộc sampling pixel):
      - csv/patch_index_train_K{PATCH_SIZE}.csv
      - csv/patch_index_val_K{PATCH_SIZE}.csv
      - csv/patch_index_test_K{PATCH_SIZE}.csv

   Patch index đã có đủ:
      - split, cluster_id
      - year, fire_id, date
      - path, height, width
      - row, col, burned

Script này phù hợp với code Ft-Transformer + CA-Transformer theo cụm:
- Ft-Transformer:
    + dùng patch_index_{split}_K{PATCH_SIZE}.csv
    + có sẵn path + cluster_id cho từng patch.
- CA-Transformer:
    + dùng scene_inventory.csv (có split + path) + event_split_csv (cluster_id).

Chạy:
    python data_preparing.py
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from numpy.lib.format import open_memmap
from pyproj import CRS, Transformer

# ============================================================
#  CONFIG CHUNG (dùng lại từ pipeline Ft/CA)
# ============================================================
from config import (
    WS_ROOT,          # thư mục gốc dữ liệu WildfireSpreadTS
    PREP_ROOT,        # thư mục data_prepared_wildfirets
    CSV_DIR,          # PREP_ROOT/csv
    VIS_ROOT,         # outputs/data_visual
    JSON_PATH,        # VIS_ROOT/data_understanding_wildfirets.json
    PATCH_SIZE,
    RANDOM_STATE,
    FEATURE_NAMES_CA,
    N_BANDS,
    BAND_FIRE,
)

# Thư mục NPY & LOG riêng cho bước data preparing
NPY_DIR = PREP_ROOT / "npy"   # nơi lưu features_*.npy & target_*.npy
LOG_DIR = PREP_ROOT / "logs"

NPY_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
#  LOGGING
# ============================================================

def setup_logger() -> logging.Logger:
    """Khởi tạo logger ghi ra cả console và file trong LOG_DIR."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"data_preparing_{ts}.log"

    logger = logging.getLogger("data_preparing")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.info("Log file: %s", log_path)
    logger.info("WS_ROOT : %s", WS_ROOT)
    logger.info("PREP_ROOT: %s", PREP_ROOT)
    logger.info("CSV_DIR : %s", CSV_DIR)
    logger.info("VIS_ROOT: %s", VIS_ROOT)
    logger.info("JSON_PATH (data understanding): %s", JSON_PATH)
    return logger


LOGGER = setup_logger()

# ============================================================
#  CẤU HÌNH SAMPLING & PATCH
# ============================================================

# Sampling pixel cho scene có cháy:
#   - Giữ tất cả pos.
#   - neg_keep = min(n_neg, NEG_PER_POS * n_pos)
#   - Trong neg_keep:
#       * 50% neg ở gần pos (bán kính NEAR_RADIUS)
#       * 50% neg random trên phần còn lại
NEG_PER_POS = 10.0          # số pixel neg trên mỗi pixel pos
NEAR_RADIUS = 3             # bán kính (pixel) để coi là "gần" pixel cháy

# Scene không cháy: chỉ lấy bớt neg
NOFIRE_NEG_SAMPLES = 50_000

# Patch index (dựa full raster, không phụ thuộc sampling pixel)
CREATE_PATCH_INDEX = True
NEG_PER_POS_PATCH = NEG_PER_POS       # tỉ lệ neg/pos cho patch
MAX_PATCH_PER_SPLIT = 200_000

# Random
np.random.seed(RANDOM_STATE)
rng = np.random.default_rng(RANDOM_STATE)

# ============================================================
#  ĐỊNH NGHĨA FEATURES
# ============================================================

FEATURE_NAMES: List[str] = list(FEATURE_NAMES_CA)
assert len(FEATURE_NAMES) == N_BANDS, "FEATURE_NAMES phải trùng số band N_BANDS trong config."

# Kiểu feature (để xử lý numeric/categorical nếu cần)
FEATURE_TYPES: List[str] = [
    "numeric",     # viirs_m11
    "numeric",     # viirs_i2
    "numeric",     # viirs_i1
    "numeric",     # ndvi
    "numeric",     # evi2
    "numeric",     # total_precip
    "numeric",     # wind_speed
    "numeric",     # wind_direction
    "numeric",     # tmin
    "numeric",     # tmax
    "numeric",     # erc
    "numeric",     # specific_humidity
    "numeric",     # slope
    "numeric",     # aspect
    "numeric",     # elevation
    "numeric",     # pdsi
    "categorical", # landcover
    "numeric",     # fc_total_precip
    "numeric",     # fc_wind_speed
    "numeric",     # fc_wind_dir
    "numeric",     # fc_temp
    "numeric",     # fc_specific_humidity
    "binary",      # active_fire
]
assert len(FEATURE_TYPES) == len(FEATURE_NAMES)

# Band target "active_fire" là index BAND_FIRE trong FEATURE_NAMES_CA
TARGET_BAND = BAND_FIRE  # 0-based index trong raster

CSV_FILES: Dict[str, Path] = {
    "train": CSV_DIR / "train_cells.csv",
    "val":   CSV_DIR / "val_cells.csv",
    "test":  CSV_DIR / "test_cells.csv",
}

# Lưu inventory scene (cell-level summary) — sẽ ghi thành CSV cuối bước
inventory: List[Dict] = []

# ============================================================
#  HELPER
# ============================================================

def ensure_affine(transform: object) -> Affine:
    """Chuyển nhiều dạng transform khác nhau về affine.Affine."""
    if isinstance(transform, Affine):
        return transform
    if isinstance(transform, (list, tuple)) and len(transform) >= 6:
        return Affine(*transform[:6])
    if isinstance(transform, str):
        nums = [
            float(x)
            for x in re.split(r"[, ()]+", transform)
            if x not in ("", "Affine")
        ]
        if len(nums) >= 6:
            return Affine(*nums[:6])
    raise ValueError(f"Transform không hợp lệ: {transform!r}")


def to_pyproj_crs(crs_like: object) -> Optional[CRS]:
    """Trả về pyproj.CRS hoặc None nếu không parse được."""
    if crs_like is None:
        return None
    try:
        return CRS.from_user_input(crs_like)
    except Exception:
        try:
            return CRS.from_string(str(crs_like))
        except Exception:
            return None


def robust_minmax01(arr: np.ndarray) -> np.ndarray:
    """Chuẩn hoá 0–1 theo percentile (1–99), bỏ NaN, fallback khi gần hằng."""
    v = np.asarray(arr, np.float32)
    mask = np.isfinite(v)
    if not mask.any():
        return np.zeros_like(v, dtype=np.float32)

    lo, hi = np.nanpercentile(v[mask], [1, 99])
    if hi <= lo:
        v_out = np.zeros_like(v, dtype=np.float32)
        v_out[~mask] = 0.0
        return v_out

    v = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    v[~mask] = 0.0
    return v.astype(np.float32)


def iter_scenes(root: Path) -> Iterable[Dict]:
    """Duyệt toàn bộ scene trong thư mục WildfireSpreadTS."""
    for year_dir in sorted(root.iterdir()):
        if not year_dir.is_dir():
            continue
        try:
            year = int(year_dir.name)
        except ValueError:
            continue

        for fire_dir in sorted(year_dir.iterdir()):
            if not fire_dir.is_dir():
                continue
            fire_name = fire_dir.name  # ví dụ 'fire_21458798'

            for tif_path in sorted(fire_dir.glob("*.tif")):
                yield {
                    "year": year,
                    "fire_id": fire_name,
                    "date": tif_path.stem,  # '2018-01-01'
                    "path": tif_path,
                }


def reset_csv_outputs() -> None:
    """Xoá file csv cũ (nếu có) trước khi chạy lại."""
    for _, path in CSV_FILES.items():
        if path.exists():
            path.unlink()
            LOGGER.info("Đã xoá file cũ: %s", path)

    inv = CSV_DIR / "scene_inventory.csv"
    if inv.exists():
        inv.unlink()
        LOGGER.info("Đã xoá inventory cũ: %s", inv)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """
    Giãn mask nhị phân với kernel vuông (2*radius+1) x (2*radius+1).
    Trả về mask bool vùng "gần" các ô có mask==1.
    """
    H, W = mask.shape
    if radius <= 0:
        return mask.astype(bool)

    src = mask.astype(bool)
    out = np.zeros_like(src, dtype=bool)

    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            src_r0 = max(0, -di)
            src_r1 = min(H, H - di)
            src_c0 = max(0, -dj)
            src_c1 = min(W, W - dj)

            dst_r0 = src_r0 + di
            dst_r1 = src_r1 + di
            dst_c0 = src_c0 + dj
            dst_c1 = src_c1 + dj

            if src_r1 <= src_r0 or src_c1 <= src_c0:
                continue

            out[dst_r0:dst_r1, dst_c0:dst_c1] |= src[src_r0:src_r1, src_c0:src_c1]

    return out

# ============================================================
#  ĐẾM CELL SAMPLE THEO SPLIT
# ============================================================

def scan_cells_per_split(
    scenes: List[Dict],
) -> Tuple[Dict[str, int], List[Dict]]:
    """
    Quét từng scene để:
      - Đọc height, width, số pixel cháy (n_pos) & không cháy (n_neg).
      - Tính số pixel được giữ lại sau sampling (n_keep_total) cho từng scene.
      - Tính tổng cell cho mỗi split để tạo memmap đúng size.

    Chiến lược sampling:

      Nếu có cháy (n_pos > 0):
        keep_pos = n_pos (giữ tất cả)
        keep_neg = min(n_neg, NEG_PER_POS * n_pos)

      Nếu không cháy:
        keep_pos = 0
        keep_neg = min(n_neg, NOFIRE_NEG_SAMPLES)
    """
    total_cells: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for scene in scenes:
        tif_path: Path = scene["path"]
        split = scene["split"]

        with rasterio.open(tif_path) as src:
            fire_raw = src.read(TARGET_BAND + 1).astype(np.float32)
            height, width = fire_raw.shape

        burned = np.where(
            np.isfinite(fire_raw) & (fire_raw > 0),
            1,
            0,
        ).astype(np.uint8)

        n_pos = int(burned.sum())
        n_total = int(burned.size)
        n_neg = n_total - n_pos

        if n_pos > 0:
            keep_pos = n_pos
            if NEG_PER_POS > 0.0:
                keep_neg = min(n_neg, int(keep_pos * NEG_PER_POS))
            else:
                keep_neg = 0
        else:
            keep_pos = 0
            keep_neg = min(n_neg, NOFIRE_NEG_SAMPLES)

        n_keep = keep_pos + keep_neg

        scene["height"] = height
        scene["width"] = width
        scene["n_pos"] = n_pos
        scene["n_neg"] = n_neg
        scene["n_keep_pos"] = keep_pos
        scene["n_keep_neg"] = keep_neg
        scene["n_keep_total"] = n_keep

        total_cells[split] += n_keep

    LOGGER.info("===== TỔNG CELL SAMPLE THEO SPLIT (kế hoạch) =====")
    for split in ["train", "val", "test"]:
        LOGGER.info(
            "  %s: %d sampled cells",
            f"{split:5s}",
            total_cells.get(split, 0),
        )

    return total_cells, scenes

# ============================================================
#  TẠO MEMMAPS
# ============================================================

def create_memmaps(
    total_cells: Dict[str, int],
    num_features: int,
) -> Tuple[Dict[str, np.memmap], Dict[str, np.memmap]]:
    """
    Tạo memmap .npy cho features_* và target_* theo từng split,
    với shape dựa trên tổng số cell SAMPLE được.
    """
    feat_maps: Dict[str, np.memmap] = {}
    tgt_maps: Dict[str, np.memmap] = {}

    for split in ["train", "val", "test"]:
        n_cells = total_cells.get(split, 0)
        if n_cells <= 0:
            LOGGER.warning(
                "[NPY] Không có cell (sample) cho split %s, bỏ qua .npy",
                split,
            )
            continue

        feat_path = NPY_DIR / f"features_{split}.npy"
        tgt_path = NPY_DIR / f"target_{split}.npy"

        feat_mm = open_memmap(
            feat_path,
            mode="w+",
            dtype="float32",
            shape=(n_cells, num_features),
        )
        tgt_mm = open_memmap(
            tgt_path,
            mode="w+",
            dtype="uint8",
            shape=(n_cells,),
        )

        feat_maps[split] = feat_mm
        tgt_maps[split] = tgt_mm

        LOGGER.info(
            "[NPY] Created memmap for %s: features=%s, target=%s",
            split,
            feat_mm.shape,
            tgt_mm.shape,
        )

    return feat_maps, tgt_maps

# ============================================================
#  XỬ LÝ 1 SCENE (SAMPLING PIXEL)
# ============================================================

def process_scene(
    scene: Dict,
    split: str,
    feat_mm: np.memmap,
    tgt_mm: np.memmap,
    offset: int,
) -> int:
    """
    Đọc 1 .tif, extract features + target, sample pixel theo tỉ lệ neg/pos,
    append vào:
      - CSV của split (append mode)
      - Memmap features_*.npy / target_*.npy với offset hiện tại.

    Chỉ sample n_keep_total pixel (pos + neg) đã tính ở scan_cells_per_split.

    Chiến lược cho scene có cháy:
      - Giữ tất cả pos.
      - neg_keep = min(n_neg, NEG_PER_POS * n_pos).
      - Trong neg_keep:
          + 50% neg ở vùng dilate(burned, NEAR_RADIUS).
          + 50% neg random trong phần còn lại (neg_far).
    """
    tif_path: Path = scene["path"]
    year = scene["year"]
    fire_id = scene["fire_id"]
    date_str = scene["date"]
    keep_pos = scene["n_keep_pos"]
    keep_neg = scene["n_keep_neg"]
    n_keep_total = scene["n_keep_total"]
    cluster_id = scene.get("cluster_id", -1)

    if n_keep_total == 0:
        LOGGER.info("[SKIP] Scene %s không giữ pixel nào.", tif_path)
        return offset

    # --- Đọc toàn bộ band ---
    with rasterio.open(tif_path) as src:
        arr = src.read().astype(np.float32)  # (bands, H, W)
        transform = ensure_affine(src.transform)
        src_crs = to_pyproj_crs(src.crs)
        h, w = src.height, src.width

    num_bands, H, W = arr.shape
    if H != h or W != w:
        LOGGER.warning(
            "[WARN] arr.shape=(%d,%d) nhưng src.height/width=(%d,%d) ở %s",
            H,
            W,
            h,
            w,
            tif_path,
        )

    height = h
    width = w

    if num_bands != N_BANDS:
        raise ValueError(
            f"Số band ({num_bands}) != N_BANDS ({N_BANDS}) ở file {tif_path}"
        )

    # --- target full ---
    fire_raw = arr[TARGET_BAND]  # TARGET_BAND là index 0-based
    burned = np.where(
        np.isfinite(fire_raw) & (fire_raw > 0),
        1,
        0,
    ).astype(np.uint8)  # (H, W)

    # --- index pos/neg full ---
    flat_idx_all = np.arange(height * width, dtype=np.int64)
    burned_flat = burned.reshape(-1)

    pos_idx_all = flat_idx_all[burned_flat == 1]
    neg_idx_all = flat_idx_all[burned_flat == 0]

    n_pos = int(pos_idx_all.size)
    n_neg = int(neg_idx_all.size)

    # ============ CHỌN INDEX POS & NEG THEO CHIẾN LƯỢC ============

    # 1) Pos: giữ tất cả (theo kế hoạch)
    if keep_pos > 0 and pos_idx_all.size > 0:
        if keep_pos < pos_idx_all.size:
            pos_idx = rng.choice(pos_idx_all, size=keep_pos, replace=False)
        else:
            pos_idx = pos_idx_all
    else:
        pos_idx = np.empty(0, dtype=np.int64)

    # 2) Neg:
    if keep_neg > 0 and neg_idx_all.size > 0:
        # Nếu có cháy: ưu tiên neg gần pos
        if n_pos > 0:
            near_mask = dilate_mask(burned, NEAR_RADIUS)
            near_mask_flat = near_mask.reshape(-1)

            neg_near_all = flat_idx_all[(burned_flat == 0) & near_mask_flat]
            neg_far_all = flat_idx_all[(burned_flat == 0) & (~near_mask_flat)]

            # 50% quota cho near, 50% cho far
            target_near = keep_neg // 2
            target_far = keep_neg - target_near

            n_near_avail = int(neg_near_all.size)
            n_far_avail = int(neg_far_all.size)

            n_near_keep = min(target_near, n_near_avail)
            n_far_keep = min(target_far, n_far_avail)

            # nếu near thiếu, dồn quota sang far
            remaining = keep_neg - (n_near_keep + n_far_keep)
            if remaining > 0:
                extra_far = min(remaining, n_far_avail - n_far_keep)
                n_far_keep += extra_far
                remaining -= extra_far

            # nếu vẫn thiếu, cố gắng lấy thêm từ near
            if remaining > 0:
                extra_near = min(remaining, n_near_avail - n_near_keep)
                n_near_keep += extra_near
                remaining -= extra_near

            neg_near_idx = (
                rng.choice(neg_near_all, size=n_near_keep, replace=False)
                if n_near_keep > 0
                else np.empty(0, dtype=np.int64)
            )
            neg_far_idx = (
                rng.choice(neg_far_all, size=n_far_keep, replace=False)
                if n_far_keep > 0
                else np.empty(0, dtype=np.int64)
            )

            neg_idx = np.concatenate([neg_near_idx, neg_far_idx])

            LOGGER.info(
                "[SAMPLE] %s | pos=%d keep_pos=%d | neg=%d keep_neg=%d "
                "(near=%d, rand=%d)",
                tif_path.name,
                n_pos,
                keep_pos,
                n_neg,
                keep_neg,
                int(neg_near_idx.size),
                int(neg_far_idx.size),
            )

        else:
            # Scene không cháy: neg random toàn scene
            n_keep_neg_eff = min(keep_neg, n_neg)
            neg_idx = rng.choice(
                neg_idx_all,
                size=n_keep_neg_eff,
                replace=False,
            )
            LOGGER.info(
                "[SAMPLE] %s | no-fire scene | neg=%d keep_neg=%d",
                tif_path.name,
                n_neg,
                int(neg_idx.size),
            )
    else:
        neg_idx = np.empty(0, dtype=np.int64)

    # 3) Gộp pos & neg
    idx_sel = np.concatenate([pos_idx, neg_idx])
    if idx_sel.size != n_keep_total:
        LOGGER.warning(
            "[WARN] n_keep_total=%d nhưng idx_sel.size=%d cho %s "
            "(keep_pos=%d, keep_neg=%d, pos_sel=%d, neg_sel=%d)",
            n_keep_total,
            idx_sel.size,
            tif_path,
            keep_pos,
            keep_neg,
            pos_idx.size,
            neg_idx.size,
        )
        n_keep_total = idx_sel.size

    # shuffle index (đỡ bias)
    if idx_sel.size > 0:
        idx_sel = rng.permutation(idx_sel)

    # --- build rr/cc ---
    rows = np.arange(height, dtype=np.int32)
    cols = np.arange(width, dtype=np.int32)
    cc, rr = np.meshgrid(cols, rows)  # (H, W)

    rr_flat = rr.reshape(-1)
    cc_flat = cc.reshape(-1)

    rr_sel = rr_flat[idx_sel]
    cc_sel = cc_flat[idx_sel]

    # --- toạ độ map ---
    x_map, y_map = ensure_affine(transform) * (cc + 0.5, rr + 0.5)
    x_flat = x_map.reshape(-1).astype("float64")
    y_flat = y_map.reshape(-1).astype("float64")

    x_sel = x_flat[idx_sel]
    y_sel = y_flat[idx_sel]

    lon = x_sel.copy()
    lat = y_sel.copy()
    if src_crs is not None:
        try:
            transformer = Transformer.from_crs(
                src_crs,
                CRS.from_epsg(4326),
                always_xy=True,
            )
            lon, lat = transformer.transform(x_sel, y_sel)
        except Exception as exc:
            LOGGER.warning(
                "[WARN] Không project được sang WGS84 cho %s: %s",
                tif_path,
                exc,
            )

    burned_sel = burned_flat[idx_sel]

    # --- features (trừ target) ---
    feat_list: List[np.ndarray] = []
    feat_cols: List[str] = []

    for bidx in range(num_bands):
        name = FEATURE_NAMES[bidx]
        ftype = FEATURE_TYPES[bidx]

        if bidx == TARGET_BAND:
            continue  # bỏ Active fire khỏi features

        band_arr = arr[bidx]

        if ftype == "numeric":
            band_arr = robust_minmax01(band_arr)
        elif ftype == "categorical":
            valid = band_arr[np.isfinite(band_arr)]
            if valid.size == 0:
                fillv = np.nan
            else:
                fillv = float(np.round(np.nanmedian(valid)))
            band_arr = np.nan_to_num(
                band_arr,
                nan=fillv,
            ).astype(np.float32)
        else:
            band_arr = np.nan_to_num(
                band_arr,
                nan=0.0,
            ).astype(np.float32)

        band_flat = band_arr.reshape(-1)
        feat_list.append(band_flat[idx_sel])  # (n_keep_total,)
        feat_cols.append(name)

    # --- DataFrame cho CSV (chỉ sample) ---
    data: Dict[str, np.ndarray] = {
        "split": np.full(
            burned_sel.shape,
            split,
            dtype=object,
        ),
        "cluster_id": np.full(
            burned_sel.shape,
            cluster_id,
            dtype=np.int32,
        ),
        "year": np.full(
            burned_sel.shape,
            year,
            dtype=np.int16,
        ),
        "fire_id": np.full(
            burned_sel.shape,
            fire_id,
            dtype=object,
        ),
        "date": np.full(
            burned_sel.shape,
            date_str,
            dtype=object,
        ),
        "row": rr_sel.astype(np.int32),
        "col": cc_sel.astype(np.int32),
        "lon": lon,
        "lat": lat,
        "burned": burned_sel.astype(np.uint8),
    }

    for col_name, vec in zip(feat_cols, feat_list):
        data[col_name] = vec.astype(np.float32)

    df_scene = pd.DataFrame(data)

    out_csv = CSV_FILES[split]
    write_header = not out_csv.exists()
    df_scene.to_csv(
        out_csv,
        mode="a",
        header=write_header,
        index=False,
    )

    # --- lưu inventory ---
    n1 = int(df_scene["burned"].sum())
    n0 = int(len(df_scene) - n1)
    inventory.append(
        {
            "split": split,
            "cluster_id": int(cluster_id),
            "year": year,
            "fire_id": fire_id,
            "date": date_str,
            "path": str(tif_path),
            "height": height,
            "width": width,
            "n_cells_sampled": int(len(df_scene)),
            "n0_sampled": n0,
            "n1_sampled": n1,
            "burned_ratio_sampled": float(n1 / max(1, len(df_scene))),
        }
    )

    # --- ghi vào memmap: features_*.npy / target_*.npy ---
    features_2d = np.stack(feat_list, axis=1).astype(np.float32)  # (n_keep, C_feat)
    target_flat = burned_sel.astype(np.uint8)                     # (n_keep,)

    end = offset + len(df_scene)
    feat_mm[offset:end, :] = features_2d
    tgt_mm[offset:end] = target_flat

    return end  # offset mới

# ============================================================
#  PATCH INDEX (FULL RASTER)
# ============================================================

def build_patch_index_for_split(
    all_scenes: List[Dict],
    split: str,
) -> None:
    """
    Tạo patch index cho 1 split, ghi ra:
      csv/patch_index_{split}_K{PATCH_SIZE}.csv

    Dựa trên toàn bộ raster (không dùng sampling pixel).
    - Mỗi dòng = 1 tâm patch (row, col).
    - Có đủ thông tin để load ảnh trực tiếp:
        + split, cluster_id
        + year, fire_id, date
        + path, height, width
        + burned (pixel tâm)
    - Sampling:
        + Lấy toàn bộ pos possible -> sample ngẫu nhiên nếu quá nhiều.
        + Sample neg theo tỉ lệ NEG_PER_POS_PATCH, tổng patch ≤ MAX_PATCH_PER_SPLIT.
    """
    scenes = [s for s in all_scenes if s["split"] == split]
    if not scenes:
        LOGGER.info(
            "[PATCH] Không có scene nào cho split %s, bỏ qua.",
            split,
        )
        return

    radius = PATCH_SIZE // 2
    pos_list: List[pd.DataFrame] = []
    neg_list: List[pd.DataFrame] = []

    LOGGER.info(
        "[PATCH] Bắt đầu tạo patch index cho split '%s' (%d scene) ...",
        split,
        len(scenes),
    )

    for scene in scenes:
        path: Path = scene["path"]
        year = scene["year"]
        fire_id = scene["fire_id"]
        date_str = scene["date"]
        cluster_id = scene.get("cluster_id", -1)

        with rasterio.open(path) as src:
            fire_raw = src.read(TARGET_BAND + 1).astype(np.float32)
            height, width = fire_raw.shape

        # Chỉ cho phép tâm patch nằm trong vùng có thể cắt được PATCH_SIZE x PATCH_SIZE
        valid_mask = np.zeros_like(fire_raw, dtype=bool)
        valid_mask[radius:height - radius, radius:width - radius] = True

        fire_bin = np.where(
            np.isfinite(fire_raw) & (fire_raw > 0),
            1,
            0,
        ).astype(np.uint8)

        pos_idx = np.flatnonzero((fire_bin == 1) & valid_mask)
        neg_idx = np.flatnonzero((fire_bin == 0) & valid_mask)

        if pos_idx.size:
            rows, cols = np.unravel_index(pos_idx, fire_bin.shape)
            pos_list.append(
                pd.DataFrame(
                    {
                        "split": split,
                        "cluster_id": np.full_like(rows, cluster_id, dtype=np.int32),
                        "year": np.full_like(rows, year, dtype=np.int16),
                        "fire_id": np.full_like(rows, fire_id, dtype=object),
                        "date": np.full_like(rows, date_str, dtype=object),
                        "path": np.full_like(rows, str(path), dtype=object),
                        "height": np.full_like(rows, height, dtype=np.int32),
                        "width": np.full_like(rows, width, dtype=np.int32),
                        "row": rows.astype(np.int32),
                        "col": cols.astype(np.int32),
                        "burned": np.ones_like(rows, dtype=np.uint8),
                    }
                )
            )

        if neg_idx.size:
            rows, cols = np.unravel_index(neg_idx, fire_bin.shape)
            neg_list.append(
                pd.DataFrame(
                    {
                        "split": split,
                        "cluster_id": np.full_like(rows, cluster_id, dtype=np.int32),
                        "year": np.full_like(rows, year, dtype=np.int16),
                        "fire_id": np.full_like(rows, fire_id, dtype=object),
                        "date": np.full_like(rows, date_str, dtype=object),
                        "path": np.full_like(rows, str(path), dtype=object),
                        "height": np.full_like(rows, height, dtype=np.int32),
                        "width": np.full_like(rows, width, dtype=np.int32),
                        "row": rows.astype(np.int32),
                        "col": cols.astype(np.int32),
                        "burned": np.zeros_like(rows, dtype=np.uint8),
                    }
                )
            )

    if not pos_list or not neg_list:
        LOGGER.warning(
            "[PATCH] Thiếu pos hoặc neg cho split %s, bỏ qua.",
            split,
        )
        return

    pos_df = pd.concat(pos_list, ignore_index=True)
    neg_df = pd.concat(neg_list, ignore_index=True)

    total_pos = len(pos_df)
    total_neg = len(neg_df)

    if total_pos == 0:
        LOGGER.warning(
            "[PATCH] Không có pixel cháy cho split %s, bỏ qua.",
            split,
        )
        return

    # --------- TÍNH SỐ POS/NEG THEO RATIO + GIỚI HẠN MAX PATCH ----------
    # pos + neg ≈ MAX_PATCH_PER_SPLIT, neg ≈ NEG_PER_POS_PATCH * pos
    # => pos ≈ MAX / (1 + NEG_PER_POS_PATCH)
    max_pos_for_ratio = MAX_PATCH_PER_SPLIT / (1.0 + NEG_PER_POS_PATCH)
    n_pos = int(min(total_pos, max_pos_for_ratio))
    n_pos = max(1, n_pos)

    n_neg = int(min(total_neg, n_pos * NEG_PER_POS_PATCH))
    total_expected = n_pos + n_neg

    LOGGER.info(
        "[PATCH] Split=%s | total_pos=%d, total_neg=%d | "
        "n_pos_sample=%d, n_neg_sample=%d, total_expected=%d",
        split,
        total_pos,
        total_neg,
        n_pos,
        n_neg,
        total_expected,
    )

    pos_sample = pos_df.sample(n=n_pos, random_state=RANDOM_STATE)
    neg_sample = neg_df.sample(n=n_neg, random_state=RANDOM_STATE)

    patch_df = pd.concat(
        [pos_sample, neg_sample],
        ignore_index=True,
    )
    patch_df = patch_df.sample(
        frac=1.0,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    out_path = CSV_DIR / f"patch_index_{split}_K{PATCH_SIZE}.csv"
    patch_df.to_csv(out_path, index=False)
    LOGGER.info(
        "[PATCH] %s: created %d patches (pos=%d, neg=%d, ratio≈%.1f) -> %s",
        split,
        len(patch_df),
        n_pos,
        n_neg,
        float(n_neg) / max(1.0, float(n_pos)),
        out_path,
    )

# ============================================================
#  MAIN
# ============================================================

def main() -> None:
    """Chuẩn bị CSV + NPY (sampling) + patch index cho WildfireSpreadTS theo cụm."""
    reset_csv_outputs()

    # ---- 1. Đọc toàn bộ scene từ WS_ROOT ----
    all_scenes: List[Dict] = list(iter_scenes(WS_ROOT))

    if not all_scenes:
        LOGGER.error("Không có scene nào trong thư mục WS_ROOT: %s", WS_ROOT)
        return

    LOGGER.info("Tìm thấy tổng cộng %d scene .tif.", len(all_scenes))

    # ---- 2. Đọc event_split_csv từ JSON data_understanding_wildfirets ----
    assert JSON_PATH.is_file(), f"Không tìm thấy JSON: {JSON_PATH}"

    with JSON_PATH.open("r", encoding="utf-8") as f:
        du_json = json.load(f)

    if "cluster_train_test_split" not in du_json:
        raise KeyError(
            "JSON không có key 'cluster_train_test_split'. "
            "Hãy chắc chắn đã chạy bước Data Understanding + Clustering."
        )

    csplit = du_json["cluster_train_test_split"]
    event_split_csv = Path(csplit["event_split_csv"]).resolve()
    if not event_split_csv.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy event_split_csv: {event_split_csv}"
        )

    df_event_split = pd.read_csv(event_split_csv)
    LOGGER.info(
        "Đã đọc event_split_csv: %s (tổng %d event, cột=%s)",
        event_split_csv,
        len(df_event_split),
        list(df_event_split.columns),
    )

    # ====== SUY RA year / fire_id NẾU THIẾU, DÙNG event_key ======
    have_year_fire = {"year", "fire_id"}.issubset(df_event_split.columns)
    have_event_key = "event_key" in df_event_split.columns

    if not have_year_fire:
        if not have_event_key:
            raise ValueError(
                "event_split_csv phải có cặp (year, fire_id) hoặc có cột 'event_key' "
                "để suy ra. Hiện tại thiếu cả hai."
            )

        LOGGER.info(
            "event_split_csv không có cột year/fire_id, "
            "đang suy ra từ event_key..."
        )

        def _parse_event_key(ev: object) -> Tuple[int, str]:
            s = str(ev).strip()
            if "/" in s:
                ys, fid = s.split("/", 1)
                return int(ys), fid
            m = re.match(r"(\d{4})[._-](fire_\d+)", s)
            if m:
                return int(m.group(1)), m.group(2)
            raise ValueError(
                f"Không parse được event_key='{s}' thành (year, fire_id). "
                "Hãy đảm bảo event_key có dạng '2018/fire_21458798' "
                "hoặc '2018_fire_21458798'."
            )

        years_fire: List[Tuple[int, str]] = [
            _parse_event_key(v) for v in df_event_split["event_key"]
        ]
        df_event_split["year"] = [y for y, _ in years_fire]
        df_event_split["fire_id"] = [fid for _, fid in years_fire]

        LOGGER.info(
            "Đã suy ra cột year & fire_id từ event_key cho %d event.",
            len(df_event_split),
        )

    # Giờ chắc chắn đã có year, fire_id
    required_cols = {"year", "fire_id", "split", "cluster_id"}
    missing_cols = required_cols - set(df_event_split.columns)
    if missing_cols:
        raise ValueError(
            f"event_split_csv thiếu các cột {missing_cols}. "
            f"Các cột hiện có: {list(df_event_split.columns)}"
        )

    df_event_split["year"] = df_event_split["year"].astype(int)
    df_event_split["fire_id"] = df_event_split["fire_id"].astype(str)
    df_event_split["cluster_id"] = df_event_split["cluster_id"].astype(int)
    df_event_split["split"] = df_event_split["split"].astype(str)

    # index (year, fire_id) -> (split, cluster_id)
    ev_index = (
        df_event_split
        .set_index(["year", "fire_id"])[["split", "cluster_id"]]
        .sort_index()
    )

    # ---- 3. Gán split & cluster_id cho từng scene ----
    counts_per_split = {"train": 0, "val": 0, "test": 0}
    n_missing = 0

    for scene in all_scenes:
        year = int(scene["year"])
        fire_id = str(scene["fire_id"])

        try:
            row = ev_index.loc[(year, fire_id)]
            split = str(row["split"])
            cluster_id = int(row["cluster_id"])
        except KeyError:
            # Nếu event không có trong event_split_csv: mặc định train, cluster=-1
            split = "train"
            cluster_id = -1
            n_missing += 1
            LOGGER.warning(
                "[SPLIT] Event %d/%s không có trong event_split_csv. "
                "Gán tạm split=train, cluster_id=-1.",
                year,
                fire_id,
            )

        if split not in {"train", "val", "test"}:
            LOGGER.warning(
                "[SPLIT] Split '%s' không hợp lệ cho %d/%s, gán thành 'train'.",
                split,
                year,
                fire_id,
            )
            split = "train"

        scene["split"] = split
        scene["cluster_id"] = cluster_id
        counts_per_split[split] += 1

    total_scenes = len(all_scenes)
    LOGGER.info("===== TỔNG QUAN SCENE SAU KHI GÁN SPLIT & CLUSTER =====")
    LOGGER.info("Tổng scene: %d", total_scenes)
    for sp in ["train", "val", "test"]:
        LOGGER.info(
            "  %s: %d scene (≈ %.2f%%)",
            f"{sp:5s}",
            counts_per_split[sp],
            100.0 * counts_per_split[sp] / max(1, total_scenes),
        )
    LOGGER.info("Số scene thuộc event không có trong event_split_csv: %d", n_missing)

    if total_scenes == 0:
        LOGGER.error("Không có scene nào để xử lý. Kiểm tra thư mục dữ liệu.")
        return

    # ---- 4. Đếm số cell SAMPLE cho mỗi split để tạo memmap ----
    total_cells, all_scenes_with_sizes = scan_cells_per_split(all_scenes)

    # Số feature: bỏ target ra
    num_features = len(FEATURE_NAMES) - 1

    feat_memmaps, tgt_memmaps = create_memmaps(
        total_cells=total_cells,
        num_features=num_features,
    )

    # Offset hiện tại trong memmap cho từng split
    offsets: Dict[str, int] = {sp: 0 for sp in ["train", "val", "test"]}

    start_time = time.time()
    LOGGER.info("===== BẮT ĐẦU XỬ LÝ CELL-LEVEL (SAMPLING) =====")
    LOGGER.info(
        "Thời điểm bắt đầu: %s",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    for idx, scene in enumerate(all_scenes_with_sizes, start=1):
        split = scene["split"]
        feat_mm = feat_memmaps.get(split)
        tgt_mm = tgt_memmaps.get(split)

        if feat_mm is None or tgt_mm is None:
            LOGGER.warning(
                "[NPY] Không có memmap cho split %s, bỏ qua scene %s",
                split,
                scene["path"],
            )
            continue

        tic = time.time()
        offsets[split] = process_scene(
            scene=scene,
            split=split,
            feat_mm=feat_mm,
            tgt_mm=tgt_mm,
            offset=offsets[split],
        )
        elapsed_scene = time.time() - tic

        total_elapsed = time.time() - start_time
        avg_per_scene = total_elapsed / idx
        remaining_scenes = total_scenes - idx
        eta_seconds = int(avg_per_scene * remaining_scenes)
        eta_str = str(timedelta(seconds=eta_seconds))
        finish_time = datetime.now() + timedelta(seconds=eta_seconds)

        year = scene["year"]
        fire_id = scene["fire_id"]
        date_str = scene["date"]

        LOGGER.info(
            "[%4d/%4d] %s | %d/%s/%s done in %.2fs | "
            "ETA còn lại ~ %s (dự kiến xong lúc %s)",
            idx,
            total_scenes,
            f"{split.upper():5s}",
            year,
            fire_id,
            date_str,
            elapsed_scene,
            eta_str,
            finish_time.strftime("%H:%M:%S"),
        )

    # ---- 5. Lưu inventory scene (có cluster_id) ----
    inv_df = pd.DataFrame(inventory)
    inv_path = CSV_DIR / "scene_inventory.csv"
    inv_df.to_csv(inv_path, index=False)

    total_time = time.time() - start_time
    LOGGER.info("===== HOÀN THÀNH CELL-LEVEL (SAMPLING) =====")
    LOGGER.info(
        "Tổng thời gian: %s",
        str(timedelta(seconds=int(total_time))),
    )
    LOGGER.info("Inventory scene lưu tại: %s", inv_path)
    if not inv_df.empty:
        LOGGER.info(
            "\nSố scene theo split/year:\n%s",
            inv_df.groupby(["split", "year"]).size(),
        )
        LOGGER.info(
            "\nTổng quan theo cụm:\n%s",
            inv_df.groupby(["split", "cluster_id"]).size(),
        )

    # ---- 6. Tạo patch index nếu bật (dựa trên full raster, không sampling) ----
    if CREATE_PATCH_INDEX:
        LOGGER.info("===== BẮT ĐẦU TẠO PATCH INDEX =====")
        for sp in ["train", "val", "test"]:
            build_patch_index_for_split(all_scenes_with_sizes, sp)
        LOGGER.info("===== HOÀN THÀNH PATCH INDEX =====")


if __name__ == "__main__":
    main()
