# ca_module/norm.py
"""
Các hàm chuẩn hoá / tiện ích cho CA:
- robust_scale_01
- normalize_raster_01_ca
- to01
- flammable_mask
- sample_RA
- kmeans_seeds_from_GT
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans


def robust_scale_01(
    x: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Chuẩn hoá x về [0,1] theo percentile, xử lý NaN.
    """
    x = x.astype(np.float32)
    mask = np.isfinite(x)

    if not mask.any():
        return np.zeros_like(x, dtype=np.float32)

    lo, hi = np.nanpercentile(x[mask], [p_low, p_high])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + eps:
        # fallback mean/std
        mean = np.nanmean(x[mask])
        std = np.nanstd(x[mask])
        if not np.isfinite(std) or std < eps:
            return np.zeros_like(x, dtype=np.float32)
        z = (x - mean) / (4.0 * std)
        z = np.clip(z, -1.0, 1.0)
        z = (z + 1.0) * 0.5
        z[~mask] = 0.0
        return z.astype(np.float32)

    y = (x - lo) / (hi - lo + eps)
    y = np.clip(y, 0.0, 1.0)
    y[~mask] = 0.0
    return y.astype(np.float32)


def normalize_raster_01_ca(arr: np.ndarray) -> np.ndarray:
    """
    Chuẩn hoá raster [H,W,C] cho CA, dùng robust_scale_01 từng band.
    """
    assert arr.ndim == 3, f"arr phải [H,W,C], hiện: {arr.shape}"
    H, W, C = arr.shape
    out = np.zeros((H, W, C), dtype=np.float32)
    for b in range(C):
        out[..., b] = robust_scale_01(arr[..., b])
    return out


def to01(x: np.ndarray, vmin: float, vmax: float, eps: float = 1e-6) -> np.ndarray:
    """
    Map tuyến tính x -> [0,1] qua [vmin, vmax].
    """
    x = x.astype(np.float32)
    y = (x - vmin) / (vmax - vmin + eps)
    y = np.clip(y, 0.0, 1.0)
    y[~np.isfinite(y)] = 0.0
    return y


def flammable_mask(
    fuel: np.ndarray,
    thr: float = 0.2,
) -> np.ndarray:
    """
    Xác định vùng có thể cháy (flammable).

    Ở đây fuel là một raster [H,W] (vd: 1 - NDVI hoặc một chỉ số nguy cơ).
    """
    fuel = fuel.astype(np.float32)
    mask = np.isfinite(fuel) & (fuel > thr)
    return mask.astype(np.uint8)


def sample_RA(
    flammable: np.ndarray,
    ra_rate: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Tạo nhiễu RA (Random Activation) trên vùng flammable.
    - flammable: [H,W] {0,1}
    - ra_rate : xác suất bật cháy ngẫu nhiên trên mỗi cell flammable.
    """
    if rng is None:
        rng = np.random.default_rng()

    flammable = flammable.astype(bool)
    H, W = flammable.shape
    ra_mask = np.zeros((H, W), dtype=np.uint8)

    if ra_rate <= 0.0 or not flammable.any():
        return ra_mask

    u = rng.random((H, W))
    ra_mask = (flammable & (u < ra_rate)).astype(np.uint8)
    return ra_mask


def kmeans_seeds_from_GT(
    gt_fire: np.ndarray,
    n_seeds: int = 10,
    random_state: int = 0,
) -> np.ndarray:
    """
    Lấy 'n_seeds' điểm seed đại diện từ GT (cluster trung tâm).
    - gt_fire: [H,W] nhị phân
    - Trả về: seeds_mask [H,W] nhị phân.
    """
    gt_fire = (gt_fire > 0).astype(np.uint8)
    ys, xs = np.where(gt_fire == 1)
    if ys.size == 0:
        return np.zeros_like(gt_fire, dtype=np.uint8)

    coords = np.stack([ys, xs], axis=1).astype(np.float32)
    n_clusters = min(n_seeds, coords.shape[0])

    km = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )
    km.fit(coords)
    centers = km.cluster_centers_
    centers = np.rint(centers).astype(int)

    H, W = gt_fire.shape
    seeds = np.zeros((H, W), dtype=np.uint8)
    for y, x in centers:
        if 0 <= y < H and 0 <= x < W:
            seeds[y, x] = 1
    return seeds
