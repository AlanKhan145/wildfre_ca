# ca_module/param_model.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import DEVICE
from .data import FireCAData
from .rule import run_transformer_ca_for_fire
from .ft_wind import (
    FT_MAP_CACHE,
    WIND_PROJ_CACHE,
    infer_Ft_map_for_fire,
    compute_wind_proj_from_maps,
)
from .env import compute_env_factor


# ======================================================================
#  ĐỊNH NGHĨA KHÔNG GIAN THAM SỐ CA
# ======================================================================

@dataclass
class CAParamSpec:
    name: str
    low: float
    high: float
    is_int: bool = False


# Các tham số tương đương phiên bản Optuna trước, mở rộng thêm T_burn, seed_k...
CA_PARAM_SPECS: List[CAParamSpec] = [
    CAParamSpec("n_steps",       15,  80,  is_int=True),   # tổng số bước CA nội bộ
    CAParamSpec("seed_k",        0,   15,  is_int=True),   # số điểm mồi (KMeans seed)
    CAParamSpec("theta",         0.20, 0.90, False),       # ngưỡng logistic center
    CAParamSpec("theta_active",  0.10, 0.70, False),       # mức p_fire trung bình
    CAParamSpec("ndvi_thr",     -0.10, 0.30,  False),
    CAParamSpec("c_w",           0.10, 3.00,  False),      # scale lân cận
    CAParamSpec("alpha_ra",      0.0,  0.8,   False),      # tỷ lệ trộn RA noise
    CAParamSpec("p0",            0.0,  0.20,  False),      # nền xác suất cháy
    CAParamSpec("gamma_ft",      0.5,  2.0,   False),      # cong Ft->hazard (env)
    CAParamSpec("gamma_w",       0.5,  2.5,   False),      # cong gió (env)
    CAParamSpec("gamma_env",     0.5,  2.5,   False),      # cong env tổng (env)
    CAParamSpec("w_self",        0.10, 0.95,  False),      # trọng số self-sustain
    CAParamSpec("damp",          0.5,  1.0,   False),      # hệ số suy giảm lửa cũ
    CAParamSpec("T_burn",        3,    40,   is_int=True), # thời gian cháy đặc trưng
    CAParamSpec("beta_age",      0.0,  2.0,   False),      # độ nhạy theo tuổi lửa
    # Trọng số objective nếu muốn dùng (không bắt buộc trong rule):
    CAParamSpec("lam_final",     0.5,  2.5,   False),
    CAParamSpec("lam_budget",    0.0,  0.6,   False),
    CAParamSpec("lam_perim",     0.0,  0.5,   False),
]

PARAM_NAMES: List[str] = [s.name for s in CA_PARAM_SPECS]


def decode_param_vector(vec: torch.Tensor) -> Dict[str, float]:
    """
    vec: Tensor shape [N_param], giá trị trong [0,1] sau sigmoid.
    Scale về [low, high], ép int nếu cần.
    """
    assert vec.ndim == 1 and vec.numel() == len(CA_PARAM_SPECS)
    out: Dict[str, float] = {}
    for i, spec in enumerate(CA_PARAM_SPECS):
        v01 = float(vec[i].item())
        v = spec.low + (spec.high - spec.low) * v01
        if spec.is_int:
            v = int(round(v))
            v = max(int(spec.low), min(int(spec.high), v))
        out[spec.name] = v
    return out


# ======================================================================
#  MÔ HÌNH DỰ ĐOÁN THAM SỐ CA TỪ META-FEATURES CỦA FIRE
# ======================================================================

class CAParamNet(nn.Module):
    """
    Mạng MLP đơn giản:
        input  : vector meta-feature của vụ cháy (per-fire)
        output : vector raw -> sigmoid -> [0,1] -> decode sang ca_params
    """

    def __init__(self, in_dim: int, hidden_dims: Sequence[int] = (64, 64)):
        super().__init__()
        layers: List[nn.Module] = []
        cur = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.1))
            cur = h
        layers.append(nn.Linear(cur, len(CA_PARAM_SPECS)))  # output logits
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, in_dim] -> trả về [B, N_param] trong [0,1]
        """
        logits = self.net(x)
        return torch.sigmoid(logits)


# ======================================================================
#  TRÍCH XUẤT META-FEATURE CHO MỖI VỤ CHÁY
# ======================================================================

def _safe_stats(arr: np.ndarray, n_out: int) -> List[float]:
    arr = np.asarray(arr, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return [0.0] * n_out
    if n_out == 2:
        return [float(arr.mean()), float(arr.std())]
    if n_out == 3:
        return [
            float(np.percentile(arr, 25)),
            float(np.percentile(arr, 50)),
            float(np.percentile(arr, 75)),
        ]
    raise ValueError("n_out phải là 2 hoặc 3")


def build_meta_features_for_fire(fire: FireCAData) -> np.ndarray:
    """
    Lấy 1 số đặc trưng tổng hợp của vụ cháy.

    Bao gồm:
      - cluster, số cell, tỉ lệ cháy, số ngày.
      - shape (bbox_ratio).
      - địa hình (slope/elevation) nếu có trong maps.
      - NDVI.
      - gió (tốc độ từ wind_u/v nếu có).
      - Ft_map & wind_proj (nếu đã precompute trong cache).
    """
    feats: List[float] = []

    # 1) Cluster id
    cid = int(getattr(fire, "cluster_id", -1))
    feats.append(float(cid))

    # 2) Quy mô cháy: số cell, tỉ lệ cháy, số ngày
    gt_final = fire.gt_final.astype(np.float32)
    total_cells = float(gt_final.size)
    burned_cells = float(gt_final.sum())
    frac_burned = burned_cells / max(1.0, total_cells)

    T_gt = int(fire.fire_seq.shape[0])
    feats.append(np.log1p(total_cells))  # log(1+N_cell)
    feats.append(frac_burned)
    feats.append(float(T_gt))

    # 3) Hình dạng vết cháy (bounding-box ratio)
    ys, xs = np.where(gt_final > 0.5)
    if len(xs) == 0:
        bbox_ratio = 0.0
    else:
        h = ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        bbox_ratio = h / max(1.0, w)
    feats.append(bbox_ratio)

    maps = fire.maps or {}

    # 4) Địa hình: slope hoặc elevation
    slope = maps.get("slope")
    elev = maps.get("elevation")
    if slope is not None:
        feats.extend(_safe_stats(slope, 2))
    elif elev is not None:
        feats.extend(_safe_stats(elev, 2))
    else:
        feats.extend([0.0, 0.0])

    # 5) NDVI (nhiên liệu)
    ndvi = maps.get("ndvi")
    if ndvi is not None:
        feats.extend(_safe_stats(ndvi, 3))
    else:
        feats.extend([0.0, 0.0, 0.0])

    # 6) Gió (tốc độ từ wind_u / wind_v nếu có)
    wu = maps.get("wind_u")
    wv = maps.get("wind_v")
    if wu is not None and wv is not None:
        wind_spd = np.sqrt(wu**2 + wv**2)
        feats.extend(_safe_stats(wind_spd, 2))
    else:
        feats.extend([0.0, 0.0])

    # 7) Ft-map (nếu có trong cache)
    key: Tuple[int, str] = (fire.year, fire.fire_id)
    ft_map = FT_MAP_CACHE.get(key, None)
    if ft_map is not None:
        feats.extend(_safe_stats(ft_map, 2))
    else:
        feats.extend([0.0, 0.0])

    # 8) wind_proj (nếu có trong cache)
    wind_proj = WIND_PROJ_CACHE.get(key, None)
    if wind_proj is not None:
        feats.extend(_safe_stats(wind_proj, 2))
    else:
        feats.extend([0.0, 0.0])

    return np.asarray(feats, dtype=np.float32)


# ======================================================================
#  DỰ ĐOÁN THAM SỐ CA CHO 1 VỤ CHÁY
# ======================================================================

def predict_ca_params_for_fire(
    fire: FireCAData,
    model: CAParamNet,
    device: torch.device | str = DEVICE,
) -> Dict[str, float]:
    """
    Trích xuất meta-feature từ fire -> model -> tham số CA (dict).
    """
    model.eval()
    with torch.no_grad():
        feat = build_meta_features_for_fire(fire)     # [F]
        x = torch.from_numpy(feat[None, :]).to(device)   # [1, F]
        vec01 = model(x)[0]  # [N_param] trong [0,1]
    params = decode_param_vector(vec01.cpu())
    return params


def run_ca_with_param_model(
    fire: FireCAData,
    model: CAParamNet,
    device: torch.device | str = DEVICE,
    ft_models: Dict[int, torch.nn.Module] | None = None,
    override_params: Dict[str, Any] | None = None,
):
    """
    Convenience: dùng model để sinh ca_params rồi chạy luôn CA-Transformer.

    - Nếu Ft_map / wind_proj đã được precompute và lưu trong cache
      (FT_MAP_CACHE, WIND_PROJ_CACHE) thì dùng luôn.
    - Nếu chưa có và ft_models != None -> suy luận Ft_map và wind_proj.
    - override_params: nếu muốn fix cứng 1 số tham số (ví dụ lam_final)
      thì truyền vào dict, sẽ ghi đè lên output từ model.

    Trả về:
        pred_seq : [T,H,W] dự đoán active_fire theo thời gian.
        FIN      : [H,W] frame cuối (active_fire cuối).
        ca_params: dict tham số CA dùng cho vụ cháy này.
    """
    # 1) Dự đoán tham số CA
    ca_params = predict_ca_params_for_fire(fire, model, device=device)
    if override_params:
        ca_params.update(override_params)

    key = (fire.year, fire.fire_id)

    # 2) Ft_map
    if key in FT_MAP_CACHE:
        ft_map = FT_MAP_CACHE[key]
    else:
        if ft_models is None:
            raise RuntimeError(
                "[run_ca_with_param_model] Ft_map chưa có trong cache và "
                "không được cung cấp ft_models để infer."
            )
        ft_map = infer_Ft_map_for_fire(fire_data=fire, ft_models=ft_models)
        FT_MAP_CACHE[key] = ft_map

    # 3) wind_proj
    if key in WIND_PROJ_CACHE:
        wind_proj = WIND_PROJ_CACHE[key]
    else:
        wind_proj = compute_wind_proj_from_maps(fire, ft_map)
        WIND_PROJ_CACHE[key] = wind_proj

    # 4) Env factor (dùng gamma_ft, gamma_w, gamma_env trong ca_params nếu có)
    env_factor = compute_env_factor(
        fire_data=fire,
        ft_map=ft_map,
        wind_proj=wind_proj,
        params=ca_params,
    )

    # 5) Chạy CA-Transformer
    pred_seq = run_transformer_ca_for_fire(
        fire_data=fire,
        env_factor=env_factor,
        params=ca_params,
    )
    FIN = pred_seq[-1]

    return pred_seq, FIN, ca_params
