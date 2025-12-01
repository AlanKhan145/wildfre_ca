# ca_module/rule.py
"""
Quy tắc CA mô phỏng LAN TRUYỀN MẶT LỬA THEO TỪNG NGÀY (time-aware, probabilistic).

Khác bản cũ:
- State_t là "mặt lửa đang cháy trong ngày t" (active fire), KHÔNG phải union.
- Burnt_t là vùng đã từng cháy (union qua mọi ngày <= t), dùng để chặn cháy lại.
- Có thêm age_t (tuổi cháy) để điều chỉnh xác suất theo tuổi lửa.

Đặc điểm:
- Sử dụng env_factor [0,1] (tính từ Ft_map + gió).
- Xác suất lan truyền p_fire được tính bằng sigmoid + noise:
      hazard = env * (w_self * active + c_w * neighbor)
      p_fire = p0 + (1 - p0) * sigmoid((hazard - theta) / s)
      p_fire <- mix với noise RA (alpha_ra)

- Tham số chính (nếu có trong params):
    + n_steps       : tổng số bước CA nội bộ cho cả vụ cháy.
    + theta         : "trung tâm" logistic của hazard.
    + theta_active  : mức p_fire mà trên đó cell thường sẽ bùng cháy.
    + c_w           : scale lân cận (neighbor).
    + w_self        : self-sustain weight (0..1).
    + damp          : hệ số suy giảm lửa cũ.
    + p0            : nền xác suất cháy.
    + alpha_ra      : tỷ lệ trộn RA noise.
    + T_burn        : thời gian cháy đặc trưng (CA step).
    + beta_age      : độ nhạy theo tuổi lửa.

- 1 ngày không phải 1 timestamp:
    + CA chạy n_steps >> (T_GT - 1).
    + Sau khi xong, nội suy theo thời gian để thu được chuỗi dài T_GT (theo ngày).
"""

from __future__ import annotations

from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from config import DEVICE
from ca_module.data import FireCAData
from ca_module.norm import kmeans_seeds_from_GT


def run_transformer_ca_for_fire(
    fire_data: FireCAData,
    env_factor: np.ndarray,
    params: Dict[str, Any],
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Chạy CA cho một vụ cháy, trả về chuỗi dự đoán active_fire theo ngày.

    Inputs
    ------
    fire_data : FireCAData
        - fire_seq: GT [T,H,W] active_fire theo ngày (dùng T, shape, để align).
        - gt_final: union [H,W] (dùng cho seed nếu cần).
    env_factor : np.ndarray
        [H,W] hazard [0,1] (đã kết hợp Ft_map + gió + gamma_*).
    params : Dict[str, Any]
        Tham số CA, có thể đến từ Optuna hoặc CAParamNet.
        Hỗ trợ các key sau (tất cả đều optional, có default):
            - n_steps      (int)
            - n_steps_scale(float)  # fallback cho Optuna cũ
            - seed_k       (int)
            - theta        (float)
            - theta_active (float)
            - c_w          (float)
            - w_self       (float)
            - damp         (float)
            - p0           (float)
            - alpha_ra     (float)
            - T_burn       (int)
            - beta_age     (float)

    Returns
    -------
    pred_seq : np.ndarray
        [T_gt,H,W] float32, mô phỏng active_fire theo ngày (0..1).
    """
    if rng is None:
        rng = np.random.default_rng()

    gt_seq = fire_data.fire_seq.astype(np.float32)  # [T_gt,H,W]
    T_gt, H, W = gt_seq.shape

    env = np.asarray(env_factor, dtype=np.float32)
    assert env.shape == (H, W), f"env_factor shape {env.shape} != ({H},{W})"

    # ---------------- Tham số với default ----------------
    # Số bước CA nội bộ
    n_steps: Optional[int] = int(params.get("n_steps", 0))
    if n_steps <= 0:
        # fallback từ n_steps_scale (phiên bản Optuna cũ)
        n_steps_scale = float(params.get("n_steps_scale", 1.0))
        base_steps = max(1, T_gt - 1)
        n_steps = max(1, int(round(base_steps * n_steps_scale)))

    seed_k = int(params.get("seed_k", 0))

    theta = float(params.get("theta", 0.3))
    theta_active = float(params.get("theta_active", 0.3))

    c_w = float(params.get("c_w", 1.0))
    w_self = float(params.get("w_self", 0.5))
    w_self = float(min(max(w_self, 0.0), 1.0))

    damp = float(params.get("damp", 0.9))
    damp = float(min(max(damp, 0.0), 1.0))

    p0 = float(params.get("p0", 0.0))
    p0 = float(min(max(p0, 0.0), 1.0))

    alpha_ra = float(params.get("alpha_ra", 0.0))
    alpha_ra = float(min(max(alpha_ra, 0.0), 1.0))

    T_burn = int(params.get("T_burn", 10))
    T_burn = max(1, T_burn)

    beta_age = float(params.get("beta_age", 0.0))
    beta_age = max(0.0, beta_age)

    # độ dốc logistic (scale hazard)
    slope_logit = 4.0  # càng lớn càng “gắt”

    # ---------------- Chuẩn bị tensor trên DEVICE ----------------
    device = DEVICE

    env_t = torch.from_numpy(env).to(device=device, dtype=torch.float32)[
        None, None
    ]  # [1,1,H,W]

    gt0 = torch.from_numpy(gt_seq[0]).to(device=device, dtype=torch.float32)[
        None, None
    ]  # [1,1,H,W]

    # Seed điểm mồi từ union GT nếu có seed_k > 0
    gt_final = torch.from_numpy(fire_data.gt_final.astype(np.float32)).to(
        device=device
    )[None, None]  # [1,1,H,W]

    if seed_k > 0:
        seeds_np = kmeans_seeds_from_GT(
            fire_data.gt_final, n_seeds=seed_k, random_state=0
        )  # [H,W]
        seeds = torch.from_numpy(seeds_np.astype(np.float32)).to(device)[None, None]
        init_active = torch.clamp(gt0 + seeds, 0.0, 1.0)
    else:
        init_active = gt0.clone()

    # state_active: mức độ cháy hiện tại (0..1)
    state_active = init_active.clone()  # [1,1,H,W]
    # burnt: đã từng cháy (union)
    burnt = torch.clamp(state_active.clone(), 0.0, 1.0)  # [1,1,H,W]
    # age: tuổi cháy (tính theo step)
    age = torch.zeros_like(state_active)  # [1,1,H,W]

    # Kernel 3x3 cho 8-neighborhood (trung tâm = 0)
    kernel = torch.ones((1, 1, 3, 3), device=device)
    kernel[0, 0, 1, 1] = 0.0

    # Chuỗi dự đoán trên time-step CA nội bộ
    seq_ca: list[np.ndarray] = []
    with torch.no_grad():
        # Bước 0: trạng thái ban đầu (ngày đầu)
        seq_ca.append(state_active.detach().cpu().numpy()[0, 0])

        for step in range(n_steps):
            # ---- Neighbor term ----
            neigh_sum = F.conv2d(state_active, kernel, padding=1)  # [1,1,H,W]
            neigh_frac = neigh_sum / 8.0  # tỉ lệ hàng xóm đang cháy (0..1)

            # ---- Self-sustain + neighbor influence ----
            # hazard_raw ~ mức kích hoạt từ lân cận & self
            hazard_raw = w_self * state_active + c_w * neigh_frac  # [1,1,H,W]

            # ---- Env modulation ----
            hazard_env = env_t * hazard_raw  # [1,1,H,W]

            # ---- Age modulation ----
            if beta_age > 0.0:
                # tuổi chuẩn hoá theo T_burn
                age_norm = age / float(T_burn)
                age_factor = torch.exp(-beta_age * age_norm)  # new → ~1, cũ → giảm
            else:
                age_factor = torch.ones_like(hazard_env)

            hazard = hazard_env * age_factor  # [1,1,H,W]

            # ---- Hazard -> p_fire bằng logistic ----
            # chuẩn hoá sơ bộ hazard về [0,1] để ổn định
            h_clamp = torch.clamp(hazard, 0.0, 1.0)
            # shift theo theta
            # logit = slope * (h_clamp - theta)
            logit = slope_logit * (h_clamp - theta)
            p_base = torch.sigmoid(logit)  # [1,1,H,W], 0..1

            # ---- Thêm nền p0 và RA noise ----
            # mix nền p0 với p_base
            p_fire = p0 + (1.0 - p0) * p_base  # 0..1

            if alpha_ra > 0.0:
                noise = torch.rand_like(p_fire)
                p_fire = (1.0 - alpha_ra) * p_fire + alpha_ra * noise

            p_fire = torch.clamp(p_fire, 0.0, 1.0)

            # ---- Chỉ cell CHƯA CHÁY mới có thể cháy tiếp ----
            fuel_mask = (burnt < 0.5).float()  # 1 = còn nhiên liệu
            p_fire = p_fire * fuel_mask

            # ---- Lấy mẫu Bernoulli cho cháy mới ----
            u = torch.rand_like(p_fire)
            new_fire = (u < p_fire).float()  # [1,1,H,W]

            # ---- Cập nhật age, burnt, state_active ----
            # age: +1 cho cell đang cháy (bao gồm lửa mới), 0 nếu không cháy
            age = (age + 1.0) * new_fire + age * (1.0 - new_fire)

            # burnt: union
            burnt = torch.clamp(burnt + new_fire, 0.0, 1.0)

            # state_active mới:
            # - nếu new_fire=1: cháy mạnh (≈1)
            # - nếu new_fire=0 nhưng đang cháy: suy giảm theo damp
            state_active = new_fire + (1.0 - new_fire) * state_active * damp
            state_active = torch.clamp(state_active, 0.0, 1.0)

            seq_ca.append(state_active.detach().cpu().numpy()[0, 0])

    pred_ca = np.stack(seq_ca, axis=0)  # [T_ca,H,W], T_ca = n_steps+1

    # ---------------- Căn chỉnh thời gian về T_gt (theo NGÀY) ----------------
    if pred_ca.shape[0] != T_gt:
        idx = np.linspace(0, pred_ca.shape[0] - 1, num=T_gt)
        idx_int = np.rint(idx).astype(int)
        idx_int = np.clip(idx_int, 0, pred_ca.shape[0] - 1)
        pred_seq = pred_ca[idx_int]
    else:
        pred_seq = pred_ca

    pred_seq = np.clip(pred_seq, 0.0, 1.0).astype(np.float32)
    return pred_seq
