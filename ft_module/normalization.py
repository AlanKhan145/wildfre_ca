# ft_module/normalization.py
from typing import Optional
import numpy as np


def normalize_raster_01(
    arr: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Chuẩn hoá từng band về [0,1] theo percentile p_low–p_high, xử lý NaN/inf,
    có fallback khi band gần như hằng số.

    arr: [H, W, C]
    """
    assert arr.ndim == 3, f"arr phải [H,W,C], hiện: {arr.shape}"
    H, W, C = arr.shape
    out = np.zeros((H, W, C), dtype=np.float32)

    for b in range(C):
        band = arr[..., b].astype(np.float32)
        # Đưa NaN/inf về NaN để dễ mask
        band[~np.isfinite(band)] = np.nan
        mask = np.isfinite(band)

        if not mask.any():
            out[..., b] = 0.0
            continue

        lo, hi = np.nanpercentile(band[mask], [p_low, p_high])

        # Band gần như hằng số / lỗi percentile -> fallback z-score clip
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi - lo < eps):
            mean = np.nanmean(band[mask])
            std = np.nanstd(band[mask])
            if (not np.isfinite(std)) or std < eps:
                nb = np.zeros_like(band, dtype=np.float32)
            else:
                nb = (band - mean) / (std * 4.0)
                nb = np.clip(nb, -1.0, 1.0)
                nb = (nb + 1.0) * 0.5
            nb[~mask] = 0.0
            out[..., b] = nb.astype(np.float32)
        else:
            nb = (band - lo) / (hi - lo + eps)
            nb = np.clip(nb, 0.0, 1.0)
            nb[~mask] = 0.0
            out[..., b] = nb.astype(np.float32)

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out
