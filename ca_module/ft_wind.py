# ca_module/ft_wind.py
"""
- FT_MAP_CACHE, WIND_PROJ_CACHE: cache Ft_map & wind_proj cho từng vụ cháy.
- infer_Ft_map_for_fire: dùng Ft-Transformer để suy ra hazard map Ft_map.
- compute_wind_proj_from_maps: (tạm thời) tạo bản đồ ảnh hưởng gió từ Ft_map.
- precompute_ft_and_wind_for_fire_list: tiện ích tính trước cho list FireCAData.
- load_ft_models_per_cluster: load Ft models từ FT_SUMMARY_CSV (dùng ft_module.inference).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio
import torch

from config import (
    DEVICE,
    PATCH_SIZE,
    FT_SUMMARY_CSV,
    BAND_FIRE,          # index band active_fire
)
from ft_module.normalization import normalize_raster_01
from ft_module.inference import load_ft_model_map
from ca_module.data import FireCAData

# ----------------------------------------------------------------------
#  CACHE
# ----------------------------------------------------------------------

FT_MAP_CACHE: Dict[Tuple[int, str], np.ndarray] = {}
WIND_PROJ_CACHE: Dict[Tuple[int, str], np.ndarray] = {}


# ----------------------------------------------------------------------
#  LOAD Ft-MODEL THEO CỤM
# ----------------------------------------------------------------------
def load_ft_models_per_cluster() -> Dict[int, torch.nn.Module]:
    """
    Load Ft-Transformer models cho tất cả cụm (dùng summary CSV toàn cục).
    Trả về: dict {cluster_id: model}.
    """
    ft_models = load_ft_model_map(summary_csv=FT_SUMMARY_CSV, device=DEVICE)
    return ft_models


# ----------------------------------------------------------------------
#  ĐỌC FEATURES TỪ 1 SNAPSHOT .TIF
# ----------------------------------------------------------------------
def _read_snapshot_features(path: Path) -> np.ndarray:
    """
    Đọc toàn bộ band trong snapshot .tif, BỎ band active_fire, rồi chuẩn hoá [0,1].

    Trả về:
        arr [H, W, C_eff] sau khi:
        - chuyển trục từ [C, H, W] -> [H, W, C_eff]
        - normalize_raster_01 từng band

    C_eff = tổng số band - 1 (bỏ band active_fire ở vị trí BAND_FIRE).
    """
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)  # [C_all,H,W]
        nodata = src.nodata

    if nodata is not None:
        arr[arr == nodata] = np.nan

    # ----- BỎ BAND_FIRE để trùng với Ft-model (train với in_ch = N_BANDS-1) -----
    C_all = arr.shape[0]
    if 0 <= BAND_FIRE < C_all:
        keep_idx = [i for i in range(C_all) if i != BAND_FIRE]
        arr = arr[keep_idx, :, :]
    # nếu BAND_FIRE không hợp lệ thì giữ nguyên (fallback)

    # [C_eff,H,W] -> [H,W,C_eff]
    arr = np.moveaxis(arr, 0, -1)
    arr = normalize_raster_01(arr)
    return arr


# ----------------------------------------------------------------------
#  SUY LUẬN Ft_map CHO 1 VỤ CHÁY
# ----------------------------------------------------------------------
def infer_Ft_map_for_fire(
    fire_data: FireCAData,
    ft_models: Dict[int, torch.nn.Module],
    patch_size: int = PATCH_SIZE,
    bs: int = 1024,
) -> np.ndarray:
    """
    Suy luận hazard map Ft_map [H,W] cho 1 vụ cháy.

    Thiết kế mới:
    - Dùng snapshot đại diện `fire_data.repr_path` (đã được chọn ở data.py
      là ngày có nhiều pixel cháy nhất).
    - Chạy sliding window patch prediction cho TẤT CẢ cell (có padding 0
      khi patch văng ra ngoài ảnh).
    - Cache theo key = (year, fire_id) để Optuna / CA stage gọi nhiều lần
      mà không phải tính lại.

    Params:
        fire_data : FireCAData (có year, fire_id, cluster_id, repr_path,...)
        ft_models : dict {cluster_id: model}
        patch_size: K (odd) – kích thước patch KxK
        bs        : batch size suy luận

    Trả về:
        ft_map [H, W] float32, giá trị ~ P(cell sẽ cháy).
    """
    key = (fire_data.year, fire_data.fire_id)
    if key in FT_MAP_CACHE:
        return FT_MAP_CACHE[key]

    cid = fire_data.cluster_id
    if cid not in ft_models:
        raise KeyError(
            f"[infer_Ft_map_for_fire] Không tìm thấy Ft-model cho cluster {cid}."
        )

    snapshot_path: Path = fire_data.repr_path
    if snapshot_path is None:
        raise ValueError(
            "[infer_Ft_map_for_fire] FireCAData không có repr_path. "
            "Hãy đảm bảo prepare_fire_ca_data_for_one_fire() thiết lập trường này."
        )

    # Đọc raster & chuẩn hoá (ĐÃ BỎ BAND_FIRE)
    x_full = _read_snapshot_features(snapshot_path)  # [H,W,C_eff]
    H, W, C = x_full.shape

    model = ft_models[cid]
    model.eval()
    model.to(DEVICE)

    radius = patch_size // 2

    # Tạo danh sách tâm patch cho toàn bộ raster
    rows = np.arange(H, dtype=np.int32)
    cols = np.arange(W, dtype=np.int32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    rr_flat = rr.ravel()
    cc_flat = cc.ravel()
    n_pixels = rr_flat.size

    ft_map = np.zeros((H, W), dtype=np.float32)

    def _extract_patch_np(r: int, c: int) -> np.ndarray:
        """
        Cắt patch KxK quanh tâm (r,c) với padding 0 ra ngoài biên.
        """
        r0 = r - radius
        c0 = c - radius
        r1 = r0 + patch_size
        c1 = c0 + patch_size

        pad_top = max(0, -r0)
        pad_left = max(0, -c0)
        pad_bottom = max(0, r1 - H)
        pad_right = max(0, c1 - W)

        r0_clamp = max(0, r0)
        c0_clamp = max(0, c0)
        r1_clamp = min(H, r1)
        c1_clamp = min(W, c1)

        patch = x_full[r0_clamp:r1_clamp, c0_clamp:c1_clamp, :]

        if any([pad_top, pad_bottom, pad_left, pad_right]):
            patch = np.pad(
                patch,
                pad_width=((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=0.0,
            )

        return patch

    start = 0
    with torch.no_grad():
        while start < n_pixels:
            end = min(start + bs, n_pixels)
            batch_rows = rr_flat[start:end]
            batch_cols = cc_flat[start:end]

            patches = np.stack(
                [
                    _extract_patch_np(int(r), int(c))
                    for r, c in zip(batch_rows, batch_cols)
                ],
                axis=0,
            )  # [B,K,K,C_eff]

            xb = (
                torch.from_numpy(patches)
                .permute(0, 3, 1, 2)  # [B,C_eff,K,K]
                .to(DEVICE, non_blocking=True)
            )

            logits = model(xb).view(-1)  # [B]
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

            ft_map[batch_rows, batch_cols] = probs
            start = end

    FT_MAP_CACHE[key] = ft_map
    print(
        f"[infer_Ft_map_for_fire] Đã tính Ft_map cho {fire_data.year}/{fire_data.fire_id} "
        f"shape={ft_map.shape}, repr={snapshot_path.name}, C_eff={C}"
    )
    return ft_map


# ----------------------------------------------------------------------
#  BẢN ĐỒ GIÓ (tạm thời dùng Ft_map làm proxy)
# ----------------------------------------------------------------------
def compute_wind_proj_from_maps(
    fire_data: FireCAData,
    ft_map: np.ndarray,
) -> np.ndarray:
    """
    Placeholder: hiện tại chưa có dữ liệu gió chi tiết nên dùng Ft_map làm proxy,
    hoặc đơn giản là ones.

    Ở đây ta chọn: wind_proj = Ft_map (chuẩn hoá 0–1 robust đơn giản).
    """
    key = (fire_data.year, fire_data.fire_id)
    if key in WIND_PROJ_CACHE:
        return WIND_PROJ_CACHE[key]

    ft_norm = ft_map.astype(np.float32)
    if np.isfinite(ft_norm).any():
        lo = np.nanpercentile(ft_norm, 1.0)
        hi = np.nanpercentile(ft_norm, 99.0)
        if hi > lo:
            ft_norm = (ft_norm - lo) / (hi - lo)
        ft_norm = np.clip(ft_norm, 0.0, 1.0)
    else:
        ft_norm = np.zeros_like(ft_norm, dtype=np.float32)

    wind_proj = ft_norm
    WIND_PROJ_CACHE[key] = wind_proj
    return wind_proj


# ----------------------------------------------------------------------
#  PRECOMPUTE Ft_map + WIND cho 1 LIST FIRE
# ----------------------------------------------------------------------
def precompute_ft_and_wind_for_fire_list(
    fires: List[FireCAData],
    ft_models: Dict[int, torch.nn.Module],
    patch_size: int = PATCH_SIZE,
    bs: int = 1024,
) -> None:
    """
    Tính trước Ft_map + wind_proj cho danh sách FireCAData,
    tránh lặp lại khi Optuna / CA-param-model gọi nhiều lần.

    Ghi vào cache:
        - FT_MAP_CACHE[(year, fire_id)]
        - WIND_PROJ_CACHE[(year, fire_id)]
    """
    for fire in fires:
        key = (fire.year, fire.fire_id)
        if key in FT_MAP_CACHE and key in WIND_PROJ_CACHE:
            continue

        ft_map = infer_Ft_map_for_fire(
            fire_data=fire,
            ft_models=ft_models,
            patch_size=patch_size,
            bs=bs,
        )
        wind_proj = compute_wind_proj_from_maps(fire, ft_map)
        FT_MAP_CACHE[key] = ft_map
        WIND_PROJ_CACHE[key] = wind_proj

        print(
            f"[precompute_ft_and_wind_for_fire_list] "
            f"Precomputed Ft_map & wind_proj cho {fire.year}/{fire.fire_id}"
        )
