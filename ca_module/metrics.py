# ca_module/metrics.py
"""
Các hàm đánh giá CA:
- boundary_length
- scores_pos_heavy
- evaluate_split_transformer_ca_for_cluster

Nâng cấp:
- Đánh giá LAN TRUYỀN THEO THỜI GIAN (toàn bộ chuỗi ngày), không chỉ frame cuối.
- Mỗi vụ cháy có:
    + F2_final    : F2 tại frame cuối (active_fire cuối).
    + F2_temporal : F2 trung bình các ngày t=1..T-1.
    + F2_union    : F2 trên union toàn bộ ngày.
- mean_f2 (cho Optuna cũ) = trung bình trên các fire của:
      0.5 * F2_final + 0.5 * F2_temporal
"""

from __future__ import annotations

from typing import Dict, Any, List

import numpy as np

from ca_module.data import FireCAData
from ca_module.ft_wind import infer_Ft_map_for_fire, compute_wind_proj_from_maps
from ca_module.env import compute_env_factor
from ca_module.rule import run_transformer_ca_for_fire


def boundary_length(mask: np.ndarray) -> float:
    """
    Độ dài biên (approx) của vùng cháy: đếm số biên khác nhãn (horiz + vert).
    """
    mask = (mask > 0).astype(np.uint8)
    v = np.sum(mask[:, 1:] != mask[:, :-1])
    h = np.sum(mask[1:, :] != mask[:-1, :])
    return float(v + h)


def _binary_scores(
    y_true: np.ndarray,
    y_prob_or_mask: np.ndarray,
    thr: float = 0.5,
) -> Dict[str, float]:
    """
    Tính các metric nhị phân (IoU, F2, Precision, Recall, ACC) với thr.
    y_prob_or_mask có thể là:
        - y_prob [0,1] (sau đó threshold)
        - mask {0,1}
    """
    y_true = (y_true > 0).astype(np.uint8).ravel()
    y_prob = np.nan_to_num(
        y_prob_or_mask, nan=0.0, posinf=0.0, neginf=0.0
    ).ravel()
    y_pred = (y_prob >= thr).astype(np.uint8)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    eps = 1e-8
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    f2 = 5 * prec * rec / (4 * prec + rec + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)

    inter = tp
    union = tp + fp + fn
    iou = inter / (union + eps)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f2": float(f2),
        "iou": float(iou),
        "acc": float(acc),
    }


def scores_pos_heavy(
    y_true: np.ndarray,
    y_prob_or_mask: np.ndarray,
    thr: float = 0.5,
) -> Dict[str, float]:
    """
    Gói metric ưu tiên lớp dương (IoU, F2 …).
    """
    return _binary_scores(y_true, y_prob_or_mask, thr=thr)


def evaluate_split_transformer_ca_for_cluster(
    fire_list: List[FireCAData],
    ca_params: Dict[str, Any],
    ft_models: Dict[int, Any],
    thr: float = 0.5,
) -> Dict[str, float]:
    """
    Chạy CA cho toàn bộ danh sách vụ cháy trong 1 cụm (split bất kỳ)
    và tính toán metric tổng hợp theo THỜI GIAN + CUỐI CÙNG.

    Trả về các key chính:
        - mean_f2           : trung bình (0.5*F2_final + 0.5*F2_temporal) trên các fire.
        - mean_f2_final     : trung bình F2 frame cuối.
        - mean_f2_temporal  : trung bình F2 trung bình theo thời gian.
        - mean_f2_union     : trung bình F2 trên union.
        - mean_iou          : IoU frame cuối (giữ để tương thích).
        - mean_boundary     : boundary trên union dự đoán.
        - n_fires           : số lượng vụ cháy.
    """
    if not fire_list:
        return {
            "mean_f2": 0.0,
            "mean_f2_final": 0.0,
            "mean_f2_temporal": 0.0,
            "mean_f2_union": 0.0,
            "mean_iou": 0.0,
            "mean_recall": 0.0,
            "mean_precision": 0.0,
            "mean_acc": 0.0,
            "mean_boundary": 0.0,
            "n_fires": 0.0,
        }

    f2_final_list = []
    f2_temporal_list = []
    f2_union_list = []
    combined_f2_list = []

    iou_final_list = []
    iou_temporal_list = []
    iou_union_list = []

    rec_final_list = []
    prec_final_list = []
    acc_final_list = []

    bd_union_list = []

    n_fires = 0

    for fire in fire_list:
        # Ft_map + wind_proj
        ft_map = infer_Ft_map_for_fire(
            fire_data=fire,
            ft_models=ft_models,
        )
        wind_proj = compute_wind_proj_from_maps(fire, ft_map)

        # Env factor
        env_factor = compute_env_factor(fire, ft_map, wind_proj, ca_params)

        # Chạy CA -> chuỗi active_fire dự đoán
        pred_seq = run_transformer_ca_for_fire(
            fire_data=fire,
            env_factor=env_factor,
            params=ca_params,
        )  # [T,H,W]

        gt_seq = fire.fire_seq.astype(np.float32)  # [T,H,W]
        if pred_seq.shape != gt_seq.shape:
            # fallback: nội suy chỉ số thời gian nếu lệch
            T_pred, H_p, W_p = pred_seq.shape
            T_gt, H_g, W_g = gt_seq.shape
            if (H_p, W_p) != (H_g, W_g):
                raise ValueError(
                    f"Shape pred_seq {pred_seq.shape} != gt_seq {gt_seq.shape}"
                )
            idx = np.linspace(0, T_pred - 1, num=T_gt)
            idx_int = np.rint(idx).astype(int)
            idx_int = np.clip(idx_int, 0, T_pred - 1)
            pred_seq = pred_seq[idx_int]

        T, H, W = gt_seq.shape

        # ----------------- 1) Metric FRAME CUỐI (active_fire) -----------------
        gt_final = gt_seq[-1]
        pred_final = pred_seq[-1]
        s_final = scores_pos_heavy(gt_final, pred_final, thr=thr)

        f2_final = s_final["f2"]
        iou_final = s_final["iou"]
        rec_final = s_final["recall"]
        prec_final = s_final["precision"]
        acc_final = s_final["acc"]

        f2_final_list.append(f2_final)
        iou_final_list.append(iou_final)
        rec_final_list.append(rec_final)
        prec_final_list.append(prec_final)
        acc_final_list.append(acc_final)

        # ----------------- 2) Metric THEO THỜI GIAN (t=1..T-1) ----------------
        if T > 1:
            f2_ts = []
            iou_ts = []
            for t in range(1, T):
                s_t = scores_pos_heavy(gt_seq[t], pred_seq[t], thr=thr)
                f2_ts.append(s_t["f2"])
                iou_ts.append(s_t["iou"])

            f2_temporal = float(np.mean(f2_ts)) if f2_ts else f2_final
            iou_temporal = float(np.mean(iou_ts)) if iou_ts else iou_final
        else:
            f2_temporal = f2_final
            iou_temporal = iou_final

        f2_temporal_list.append(f2_temporal)
        iou_temporal_list.append(iou_temporal)

        # ----------------- 3) Metric trên UNION toàn bộ ngày ------------------
        gt_union = (gt_seq > 0.5).any(axis=0).astype(np.uint8)
        pred_union = (pred_seq > 0.5).any(axis=0).astype(np.uint8)

        s_union = scores_pos_heavy(gt_union, pred_union, thr=thr)
        f2_union = s_union["f2"]
        iou_union = s_union["iou"]

        f2_union_list.append(f2_union)
        iou_union_list.append(iou_union)

        # Boundary (union dự đoán)
        bd = boundary_length(pred_union)
        bd_union_list.append(bd)

        # ----------------- 4) Kết hợp F2_final + F2_temporal ------------------
        combined_f2 = 0.5 * f2_final + 0.5 * f2_temporal
        combined_f2_list.append(combined_f2)

        n_fires += 1

    # --------- Trung bình trên toàn cụm ---------
    mean_f2_final = float(np.mean(f2_final_list)) if f2_final_list else 0.0
    mean_f2_temporal = (
        float(np.mean(f2_temporal_list)) if f2_temporal_list else 0.0
    )
    mean_f2_union = float(np.mean(f2_union_list)) if f2_union_list else 0.0
    mean_f2 = float(np.mean(combined_f2_list)) if combined_f2_list else 0.0

    mean_iou_final = float(np.mean(iou_final_list)) if iou_final_list else 0.0
    mean_iou_temporal = (
        float(np.mean(iou_temporal_list)) if iou_temporal_list else 0.0
    )
    mean_iou_union = float(np.mean(iou_union_list)) if iou_union_list else 0.0

    mean_rec = float(np.mean(rec_final_list)) if rec_final_list else 0.0
    mean_prec = float(np.mean(prec_final_list)) if prec_final_list else 0.0
    mean_acc = float(np.mean(acc_final_list)) if acc_final_list else 0.0
    mean_bd = float(np.mean(bd_union_list)) if bd_union_list else 0.0

    return {
        # Objective chính cho Optuna (bản cũ): F2 kết hợp toàn thời gian + cuối cùng
        "mean_f2": mean_f2,
        # Phần tách riêng để debug/ báo cáo
        "mean_f2_final": mean_f2_final,
        "mean_f2_temporal": mean_f2_temporal,
        "mean_f2_union": mean_f2_union,
        "mean_iou": mean_iou_final,           # giữ tên cũ cho tương thích
        "mean_iou_final": mean_iou_final,
        "mean_iou_temporal": mean_iou_temporal,
        "mean_iou_union": mean_iou_union,
        "mean_recall": mean_rec,
        "mean_precision": mean_prec,
        "mean_acc": mean_acc,
        "mean_boundary": mean_bd,             # boundary trên union dự đoán
        "n_fires": float(n_fires),
    }
