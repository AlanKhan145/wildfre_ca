# ca_module/env.py
"""
Tính env_factor cho CA từ:
- Ft_map (hazard tĩnh, đã hiệu chỉnh theo theta_ft per-cluster).
- wind_proj (ảnh hưởng gió – đã chuẩn hoá).
- Các tham số gamma_* để điều chỉnh độ cong phân phối.

Env_factor được chuẩn hoá về [0,1], càng lớn càng dễ cháy/lan.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

from config import CA_CLUSTER_RULE_ROOT
from ca_module.norm import robust_scale_01
from ca_module.data import FireCAData

# ======================================================================
#  LOAD THETA_FT TỐI ƯU THEO CỤM (TỪ ft_eval_stage)
# ======================================================================

_THETA_FT_MAP: Dict[int, float] = {}
_THETA_FT_LOADED: bool = False
_THETA_FT_WARNED: bool = False


def _load_theta_ft_map() -> None:
    """
    Load bảng theta_ft tối ưu theo cụm từ:
        CA_CLUSTER_RULE_ROOT/ft_map_train_cluster_summary.csv

    Cột cần có:
        - cluster_id
        - theta_ft
    """
    global _THETA_FT_MAP, _THETA_FT_LOADED, _THETA_FT_WARNED

    if _THETA_FT_LOADED:
        return

    summary_path: Path = CA_CLUSTER_RULE_ROOT / "ft_map_train_cluster_summary.csv"
    if not summary_path.is_file():
        if not _THETA_FT_WARNED:
            print(
                "[CA][WARN] Không tìm thấy ft_map_train_cluster_summary.csv "
                "-> dùng theta_ft mặc định = 0.5 cho mọi cụm."
            )
        _THETA_FT_LOADED = True
        _THETA_FT_WARNED = True
        return

    try:
        df = pd.read_csv(summary_path)
        if "cluster_id" in df.columns and "theta_ft" in df.columns:
            for _, row in df.iterrows():
                cid = int(row["cluster_id"])
                theta = float(row["theta_ft"])
                if 0.0 < theta < 1.0 and np.isfinite(theta):
                    _THETA_FT_MAP[cid] = theta
        else:
            if not _THETA_FT_WARNED:
                print(
                    f"[CA][WARN] File {summary_path} không có cột "
                    "'cluster_id' và 'theta_ft' -> dùng theta_ft=0.5."
                )
    except Exception as e:
        if not _THETA_FT_WARNED:
            print(f"[CA][WARN] Lỗi khi đọc {summary_path}: {e}")
            print("[CA][WARN] Dùng theta_ft mặc định = 0.5 cho mọi cụm.")

    _THETA_FT_LOADED = True
    _THETA_FT_WARNED = True


def get_theta_ft_for_cluster(cluster_id: int, default: float = 0.5) -> float:
    """
    Lấy theta_ft tối ưu cho 1 cụm từ bảng summary.
    Nếu không tìm thấy thì trả về `default` (mặc định 0.5).
    """
    if not _THETA_FT_LOADED:
        _load_theta_ft_map()

    return float(_THETA_FT_MAP.get(int(cluster_id), float(default)))


# ======================================================================
#  MAPPING Ft_map -> HAZARD (S-SHAPE QUANH THETA_FT)
# ======================================================================

def ft_prob_to_hazard(
    ft_map: np.ndarray,
    theta_ft: float,
    gamma: float = 1.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Biến Ft_map (prob 0–1 từ Ft-Transformer) thành hazard [0,1],
    dùng ngưỡng theta_ft đã tối ưu per-cluster.

    Ý tưởng:
      - 0 <= p < theta_ft  -> hazard từ 0 -> 0.5 (phân phối lũy thừa).
      - theta_ft <= p <= 1 -> hazard từ 0.5 -> 1.0 (phân phối lũy thừa).
      - gamma > 1  -> cong mạnh (nhạy quanh theta_ft hơn).
      - gamma = 1  -> tuyến tính đơn giản.
    """
    p = np.asarray(ft_map, dtype=np.float32)
    p = np.clip(p, 0.0, 1.0)
    h = np.zeros_like(p, dtype=np.float32)

    # Fix theta_ft & gamma nếu nhập vào không hợp lệ
    if (not np.isfinite(theta_ft)) or not (0.0 < theta_ft < 1.0):
        theta_ft = 0.5

    gamma = float(gamma)
    if (not np.isfinite(gamma)) or gamma <= 0.0:
        gamma = 1.0

    below = p < theta_ft
    above = ~below

    # Vùng dưới ngưỡng: map 0 -> 0, theta -> ~0.5
    if np.any(below):
        z = p[below] / max(theta_ft, eps)
        z = np.clip(z, 0.0, 1.0)
        h[below] = 0.5 * np.power(z, gamma, dtype=np.float32)

    # Vùng trên ngưỡng: map theta -> 0.5, 1 -> 1
    if np.any(above):
        z = (p[above] - theta_ft) / max(1.0 - theta_ft, eps)
        z = np.clip(z, 0.0, 1.0)
        h[above] = 0.5 + 0.5 * np.power(z, gamma, dtype=np.float32)

    h[~np.isfinite(h)] = 0.0
    return h.astype(np.float32)


# ======================================================================
#  ENV FACTOR = KẾT HỢP Ft_hazard + GIÓ (CÓ GAMMA_*)
# ======================================================================

def compute_env_factor(
    fire_data: FireCAData,
    ft_map: np.ndarray,
    wind_proj: np.ndarray,
    params: Dict[str, Any],
) -> np.ndarray:
    """
    Tính env_factor [H,W] từ Ft_map và wind_proj.

    ft_map    : [H,W] xác suất cháy từ Ft-Transformer (0–1).
    wind_proj : [H,W] ảnh hưởng gió đã chuẩn hoá trước (có thể âm/dương).

    params có thể gồm:
        - alpha_ft   : trọng số cho Ft_hazard (default 1.0)
        - alpha_wind : trọng số cho wind_proj (default 1.0)
        - gamma_ft   : độ cong mapping Ft_prob -> hazard (default 1.5)
        - gamma_w    : độ cong mapping gió (default 1.0 = tuyến tính)
        - gamma_env  : độ cong cuối cùng trên env_raw (default 1.0)

    Trả về:
        env_factor [H,W] đã chuẩn hoá robust về [0,1].
    """
    # ---------------- Tham số từ params ----------------
    alpha_ft = float(params.get("alpha_ft", 1.0))
    alpha_wind = float(params.get("alpha_wind", 1.0))
    gamma_ft = float(params.get("gamma_ft", 1.5))
    gamma_w = float(params.get("gamma_w", 1.0))
    gamma_env = float(params.get("gamma_env", 1.0))

    # ---------------- Kiểm tra / ép shape ----------------
    ft_map = np.asarray(ft_map, dtype=np.float32)
    wind_proj = np.asarray(wind_proj, dtype=np.float32)

    if ft_map.ndim == 3 and ft_map.shape[-1] == 1:
        ft_map = ft_map[..., 0]
    if wind_proj.ndim == 3 and wind_proj.shape[-1] == 1:
        wind_proj = wind_proj[..., 0]

    if ft_map.shape != wind_proj.shape:
        raise ValueError(
            f"[compute_env_factor] ft_map shape {ft_map.shape} "
            f"!= wind_proj shape {wind_proj.shape}"
        )

    # ---------------- 1) Lấy theta_ft cho cụm ---------------
    cluster_id = int(getattr(fire_data, "cluster_id", -1))
    theta_ft = get_theta_ft_for_cluster(cluster_id, default=0.5)

    # ---------------- 2) Ft_hazard (0–1) --------------------
    ft_hazard = ft_prob_to_hazard(ft_map, theta_ft=theta_ft, gamma=gamma_ft)

    # ---------------- 3) Wind_norm (0–1) --------------------
    wind_norm = robust_scale_01(wind_proj)        # robust về [0,1]
    wind_norm = np.clip(wind_norm, 0.0, 1.0)
    if np.isfinite(gamma_w) and gamma_w > 0.0 and gamma_w != 1.0:
        wind_norm = np.power(wind_norm, gamma_w, dtype=np.float32)

    # ---------------- 4) Kết hợp thành env_raw --------------
    env_raw = alpha_ft * ft_hazard + alpha_wind * wind_norm
    env_raw = np.asarray(env_raw, dtype=np.float32)
    env_raw[~np.isfinite(env_raw)] = 0.0

    # Cong thêm 1 lần nữa nếu cần
    if np.isfinite(gamma_env) and gamma_env > 0.0 and gamma_env != 1.0:
        env_raw = np.clip(env_raw, 0.0, None)
        env_raw = np.power(env_raw, gamma_env, dtype=np.float32)

    # ---------------- 5) Chuẩn hoá robust [0,1] --------------
    env = robust_scale_01(env_raw)
    env = np.clip(env, 0.0, 1.0)
    env[~np.isfinite(env)] = 0.0

    return env.astype(np.float32)
