# ca_module/optuna_ca.py
"""
Tối ưu tham số CA theo cụm bằng Optuna.

Yêu cầu:
- Mỗi cụm: dùng TẤT CẢ các vụ cháy thuộc split='train' để tối ưu
  (không tách train/val nữa).
- Hàm mục tiêu tính điểm trung bình trên toàn bộ vụ cháy trong cụm,
  trong đó mỗi vụ được đánh giá theo CẢ QUÁ TRÌNH LAN TRUYỀN:
    + F2 / IoU tại từng ngày.
    + F2 / IoU tại khung cuối.

Objective (mean_score) = mean_fire(0.6 * F2_final + 0.4 * F2_seq_mean).

Nâng cấp:
- Thêm tham số thr_eval (0.3–0.7) để Optuna tự tìm threshold tốt nhất
  cho bộ dữ liệu cực lệch (nhiều pixel không cháy).
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
import torch

from config import (
    DEVICE,
    RANDOM_STATE,
    PATCH_SIZE,
    N_TRIALS_CA_CLUSTER,
    CA_CLUSTER_RULE_ROOT,  # thư mục gốc lưu kết quả CA theo cụm
)

from ca_module.data import build_fire_data_for_cluster, FireCAData
from ca_module.ft_wind import (
    load_ft_models_per_cluster,
    precompute_ft_and_wind_for_fire_list,
    infer_Ft_map_for_fire,
    compute_wind_proj_from_maps,
)
from ca_module.env import compute_env_factor
from ca_module.rule import run_transformer_ca_for_fire
from ca_module.metrics import scores_pos_heavy, boundary_length


# ======================================================================
#  KHÔNG GIAN THAM SỐ CA
# ======================================================================


def suggest_ca_params(trial: optuna.trial.Trial) -> Dict[str, Any]:
    """
    Không gian tham số cho CA (bản đơn giản, dùng cho Optuna).

    Một số tham số cơ bản:
    - theta: ngưỡng bùng cháy trong CA (không phải theta_ft của Ft-map)
    - n_steps_scale: scale số bước CA so với T_GT-1
    - alpha_ft, alpha_wind: trọng số env_factor
    - gamma_ft, gamma_w, gamma_env: mũ phi tuyến cho hazard / gió / env tổng
    - thr_eval: ngưỡng nhị phân hoá xác suất khi tính metric (0.3–0.7)
    """
    theta = trial.suggest_float("theta", 0.1, 0.8)
    n_steps_scale = trial.suggest_float("n_steps_scale", 0.5, 2.0)

    alpha_ft = trial.suggest_float("alpha_ft", 0.5, 2.0)
    alpha_wind = trial.suggest_float("alpha_wind", 0.0, 2.0)

    gamma_ft = trial.suggest_float("gamma_ft", 0.5, 3.0)
    gamma_w = trial.suggest_float("gamma_w", 0.5, 3.0)
    gamma_env = trial.suggest_float("gamma_env", 0.5, 3.0)

    # Threshold đánh giá (deal dữ liệu lệch)
    thr_eval = trial.suggest_float("thr_eval", 0.3, 0.7)

    params = {
        "theta": theta,
        "n_steps_scale": n_steps_scale,
        "alpha_ft": alpha_ft,
        "alpha_wind": alpha_wind,
        "gamma_ft": gamma_ft,
        "gamma_w": gamma_w,
        "gamma_env": gamma_env,
        "thr_eval": thr_eval,
    }
    return params


# ======================================================================
#  HÀM ĐÁNH GIÁ CA THEO TOÀN BỘ CHUỖI NGÀY
# ======================================================================


def evaluate_temporal_ca_for_cluster(
    fire_list: List[FireCAData],
    ca_params: Dict[str, Any],
    ft_models: Dict[int, torch.nn.Module],
    thr: float = 0.5,
) -> Dict[str, float]:
    """
    Đánh giá CA trên 1 cụm, xét TOÀN BỘ TRÌNH TỰ LAN TRUYỀN.

    Với mỗi fire:
        - Chạy Ft_map + wind_proj + env_factor + CA -> pred_seq [T,H,W].
        - Tính:
            + F2_final, IoU_final trên khung cuối.
            + F2_seq_mean, IoU_seq_mean: trung bình F2/IoU từ ngày 1..T-1.
        - Điểm fire:
            score_fire = 0.6 * F2_final + 0.4 * F2_seq_mean

    Trả về:
        {
          "mean_score": ...,
          "mean_f2_final": ...,
          "mean_iou_final": ...,
          "mean_f2_seq": ...,
          "mean_iou_seq": ...,
          "mean_boundary": ...,
          "n_fires": ...
        }
    """
    if not fire_list:
        return {
            "mean_score": 0.0,
            "mean_f2_final": 0.0,
            "mean_iou_final": 0.0,
            "mean_f2_seq": 0.0,
            "mean_iou_seq": 0.0,
            "mean_boundary": 0.0,
            "n_fires": 0.0,
        }

    # Threshold đánh giá: lấy từ ca_params nếu có, fallback = thr
    thr_eval = float(ca_params.get("thr_eval", thr))

    score_list: List[float] = []
    f2_final_list: List[float] = []
    iou_final_list: List[float] = []
    f2_seq_list: List[float] = []
    iou_seq_list: List[float] = []
    bd_list: List[float] = []
    n_fires = 0

    for fire in fire_list:
        # Ft_map + wind_proj (dùng cache đã precompute)
        ft_map = infer_Ft_map_for_fire(fire_data=fire, ft_models=ft_models)
        wind_proj = compute_wind_proj_from_maps(fire, ft_map)

        # Env factor
        env_factor = compute_env_factor(fire, ft_map, wind_proj, ca_params)

        # Chạy CA -> chuỗi dự đoán
        pred_seq = run_transformer_ca_for_fire(
            fire_data=fire,
            env_factor=env_factor,
            params=ca_params,
        )  # [T_pred,H,W], đã resample về T_GT bên trong

        gt_seq = fire.fire_seq.astype(np.float32)
        T_gt = gt_seq.shape[0]

        if pred_seq.shape[0] != T_gt:
            # Phòng hờ nếu có lệch
            idx = np.linspace(0, pred_seq.shape[0] - 1, num=T_gt)
            idx = np.rint(idx).astype(int)
            idx = np.clip(idx, 0, pred_seq.shape[0] - 1)
            pred_seq = pred_seq[idx]

        # --- Khung cuối ---
        s_final = scores_pos_heavy(gt_seq[-1], pred_seq[-1], thr=thr_eval)
        f2_final = float(s_final.get("f2", 0.0))
        iou_final = float(s_final.get("iou", 0.0))

        # --- Các khung trung gian (từ ngày 1..T-1) ---
        f2_ts: List[float] = []
        iou_ts: List[float] = []

        if T_gt > 1:
            for t in range(1, T_gt):
                s_t = scores_pos_heavy(gt_seq[t], pred_seq[t], thr=thr_eval)
                f2_ts.append(float(s_t.get("f2", 0.0)))
                iou_ts.append(float(s_t.get("iou", 0.0)))
            f2_seq_mean = float(np.mean(f2_ts)) if f2_ts else f2_final
            iou_seq_mean = float(np.mean(iou_ts)) if iou_ts else iou_final
        else:
            # Chỉ có 1 frame -> dùng luôn final
            f2_seq_mean = f2_final
            iou_seq_mean = iou_final

        # --- Boundary length trên khung cuối (để quan sát độ "răng cưa") ---
        bd = boundary_length(pred_seq[-1])

        # --- Điểm cho fire ---
        score_fire = 0.6 * f2_final + 0.4 * f2_seq_mean

        score_list.append(score_fire)
        f2_final_list.append(f2_final)
        iou_final_list.append(iou_final)
        f2_seq_list.append(f2_seq_mean)
        iou_seq_list.append(iou_seq_mean)
        bd_list.append(float(bd))
        n_fires += 1

    def _safe_mean(xs: List[float]) -> float:
        if not xs:
            return 0.0
        v = float(np.mean(xs))
        return 0.0 if math.isnan(v) else v

    metrics = {
        "mean_score": _safe_mean(score_list),
        "mean_f2_final": _safe_mean(f2_final_list),
        "mean_iou_final": _safe_mean(iou_final_list),
        "mean_f2_seq": _safe_mean(f2_seq_list),
        "mean_iou_seq": _safe_mean(iou_seq_list),
        "mean_boundary": _safe_mean(bd_list),
        "n_fires": float(n_fires),
    }
    return metrics


# ======================================================================
#  HÀM MỤC TIÊU CHO MỘT CỤM
# ======================================================================


def make_objective_for_cluster(
    cluster_id: int,
    fire_list: List[FireCAData],
    ft_models: Dict[int, torch.nn.Module],
    direction: str = "maximize",
) -> Callable[[optuna.trial.Trial], float]:
    """
    Tạo hàm mục tiêu cho Optuna trên một cụm:

    - Dùng TOÀN BỘ fire_list (TRAIN fires).
    - Trọng tâm: học được LAN TRUYỀN THEO THỜI GIAN:
        + F2 / IoU từng ngày.
        + F2 / IoU khung cuối.

    Objective = mean_score = mean_fire(0.6 * F2_final + 0.4 * F2_seq_mean).
    """

    def objective(trial: optuna.trial.Trial) -> float:
        ca_params = suggest_ca_params(trial)

        metrics = evaluate_temporal_ca_for_cluster(
            fire_list=fire_list,
            ca_params=ca_params,
            ft_models=ft_models,
            thr=0.5,
        )
        mean_score = float(metrics.get("mean_score", 0.0))
        if math.isnan(mean_score):
            mean_score = 0.0

        # Log thêm các metric phụ để phân tích sau
        trial.set_user_attr("mean_score", mean_score)
        trial.set_user_attr("mean_f2_final", metrics.get("mean_f2_final", 0.0))
        trial.set_user_attr("mean_iou_final", metrics.get("mean_iou_final", 0.0))
        trial.set_user_attr("mean_f2_seq", metrics.get("mean_f2_seq", 0.0))
        trial.set_user_attr("mean_iou_seq", metrics.get("mean_iou_seq", 0.0))
        trial.set_user_attr("mean_boundary", metrics.get("mean_boundary", 0.0))
        trial.set_user_attr("n_fires", metrics.get("n_fires", 0.0))

        if direction == "maximize":
            return mean_score
        else:
            return -mean_score

    return objective


# ======================================================================
#  TỐI ƯU NHIỀU CỤM (GLOBAL)
# ======================================================================


def optimize_all_clusters(
    cluster_ids: Optional[List[int]] = None,
    n_trials: int = N_TRIALS_CA_CLUSTER,
    split: str = "train",
    storage: Optional[str] = None,
    load_if_exists: bool = True,
    direction: str = "maximize",
) -> pd.DataFrame:
    """
    Tối ưu CA cho nhiều cụm.

    - cluster_ids: nếu None thì tự tìm từ event_split (các cụm có split='train').
    - n_trials: số trial Optuna cho mỗi cụm.
    - split: dùng 'train' để tối ưu (theo yêu cầu).
    - direction: 'maximize' (mean_score) hoặc 'minimize'.
    """
    CA_CLUSTER_RULE_ROOT.mkdir(parents=True, exist_ok=True)

    from ft_module.dataset import discover_clusters_for_split

    if cluster_ids is None:
        cluster_ids = discover_clusters_for_split(split=split)
        print(
            f"[optimize_all_clusters] cluster_ids=None -> "
            f"suy ra từ split='{split}': {cluster_ids}"
        )

    if not cluster_ids:
        raise RuntimeError("[optimize_all_clusters] Không có cụm nào để tối ưu.")

    # Load Ft-models một lần cho tất cả cụm
    ft_models = load_ft_models_per_cluster()
    if not ft_models:
        raise RuntimeError(
            "[optimize_all_clusters] Không load được Ft-model nào từ FT_SUMMARY_CSV."
        )

    all_records: List[Dict[str, Any]] = []

    for cid in sorted(cluster_ids):
        print("\n" + "=" * 80)
        print(f"[CA][CLUSTER {cid}] Bắt đầu tối ưu CA bằng Optuna")
        print("=" * 80)

        # Kiểm tra có Ft-model cho cụm này không
        if cid not in ft_models:
            print(
                f"[CA][CLUSTER {cid}] KHÔNG có Ft-model trong ft_models -> bỏ qua cụm này."
            )
            continue

        # Chuẩn bị fire_list cho cụm: dùng split='train'
        cluster_splits = build_fire_data_for_cluster(cid, min_burned=0)
        fire_list = cluster_splits.get(split, [])
        if not fire_list:
            print(
                f"[CA][CLUSTER {cid}] Không có vụ cháy nào ở split='{split}' -> bỏ qua."
            )
            continue

        # Precompute Ft_map, wind_proj cho cụm này (dùng cache)
        precompute_ft_and_wind_for_fire_list(
            fires=fire_list,
            ft_models=ft_models,
            patch_size=PATCH_SIZE,
            bs=1024,
        )

        # Thiết lập Optuna study
        study_name = f"ca_cluster_{cid:02d}"
        storage_url = storage if storage is not None else None

        study = optuna.create_study(
            study_name=study_name,
            direction=direction,
            storage=storage_url,
            load_if_exists=load_if_exists,
        )

        objective = make_objective_for_cluster(
            cluster_id=cid,
            fire_list=fire_list,
            ft_models=ft_models,
            direction=direction,
        )

        t0 = time.time()
        study.optimize(objective, n_trials=n_trials)
        t1 = time.time()

        best_trial = study.best_trial
        best_params = best_trial.params
        best_value = float(best_trial.value)  # = mean_score (hoặc -mean_score)

        # Lấy lại các user_attr
        mean_score = best_trial.user_attrs.get("mean_score", best_value)
        mean_f2_final = best_trial.user_attrs.get("mean_f2_final", 0.0)
        mean_iou_final = best_trial.user_attrs.get("mean_iou_final", 0.0)
        mean_f2_seq = best_trial.user_attrs.get("mean_f2_seq", 0.0)
        mean_iou_seq = best_trial.user_attrs.get("mean_iou_seq", 0.0)
        mean_boundary = best_trial.user_attrs.get("mean_boundary", 0.0)
        n_fires = best_trial.user_attrs.get("n_fires", 0.0)

        print(f"[CA][CLUSTER {cid}] Done Optuna: best_value={best_value:.4f}")
        print(
            f"  mean_score={mean_score:.4f}, "
            f"mean_f2_final={mean_f2_final:.4f}, mean_f2_seq={mean_f2_seq:.4f}, "
            f"mean_iou_final={mean_iou_final:.4f}, mean_iou_seq={mean_iou_seq:.4f}"
        )
        print(f"  mean_boundary={mean_boundary:.2f}, n_fires={n_fires}")
        print(f"  best_params: {best_params}")
        print(f"  time={(t1 - t0):.1f}s")

        # Ghi ra JSON / CSV cho cụm này
        cluster_dir = CA_CLUSTER_RULE_ROOT / f"cluster_{cid:02d}"
        cluster_dir.mkdir(parents=True, exist_ok=True)

        best_json_path = cluster_dir / "best_ca_params.json"
        with best_json_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "cluster_id": cid,
                    "direction": direction,
                    "objective": "mean_score",
                    "best_value": best_value,
                    "mean_score": float(mean_score),
                    "best_params": best_params,
                    "mean_f2_final": float(mean_f2_final),
                    "mean_f2_seq": float(mean_f2_seq),
                    "mean_iou_final": float(mean_iou_final),
                    "mean_iou_seq": float(mean_iou_seq),
                    "mean_boundary": float(mean_boundary),
                    "n_fires": float(n_fires),
                    "n_trials": int(len(study.trials)),
                    "time_sec": float(t1 - t0),
                    "created_at": datetime.utcnow().isoformat() + "Z",
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[CA][CLUSTER {cid}] Lưu best_ca_params -> {best_json_path}")

        trials_df = study.trials_dataframe()
        trials_csv_path = cluster_dir / "optuna_trials.csv"
        trials_df.to_csv(trials_csv_path, index=False)
        print(f"[CA][CLUSTER {cid}] Lưu optuna_trials -> {trials_csv_path}")

        record = {
            "cluster_id": cid,
            "best_value": best_value,
            "mean_score": float(mean_score),
            "mean_f2_final": float(mean_f2_final),
            "mean_f2_seq": float(mean_f2_seq),
            "mean_iou_final": float(mean_iou_final),
            "mean_iou_seq": float(mean_iou_seq),
            "mean_boundary": float(mean_boundary),
            "n_fires": float(n_fires),
            "n_trials": int(len(study.trials)),
            "time_sec": float(t1 - t0),
            **{f"param_{k}": v for k, v in best_params.items()},
        }
        all_records.append(record)

    if not all_records:
        print("[optimize_all_clusters] Không có cụm nào tối ưu thành công.")
        return pd.DataFrame()

    summary_df = pd.DataFrame(all_records)
    summary_df = summary_df.sort_values("cluster_id")

    summary_csv_path = CA_CLUSTER_RULE_ROOT / "ca_cluster_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"[optimize_all_clusters] Lưu summary cho tất cả cụm -> {summary_csv_path}")

    return summary_df


# ======================================================================
#  TỐI ƯU CHO MỘT CỤM (DÙNG TRONG CLUSTER_PIPELINE)
# ======================================================================


def optimize_ca_for_one_cluster(
    cid: int,
    ft_model_map: Dict[int, torch.nn.Module],
    n_trials: int = N_TRIALS_CA_CLUSTER,
    direction: str = "maximize",
) -> Dict[str, Any]:
    """
    Tối ưu CA cho MỘT cụm, dùng chung ý tưởng với optimize_all_clusters
    nhưng:
        - Dùng Ft-model map được truyền từ ngoài (đã load riêng cho cụm).
        - Chỉ optimize cho cluster_id = cid.

    Trả về:
        - dict summary cho cụm đó (hoặc {} nếu fail).
    """
    print("\n" + "=" * 80)
    print(f"[CA][CLUSTER {cid}] Tối ưu CA (optimize_ca_for_one_cluster)")
    print("=" * 80)

    if cid not in ft_model_map:
        print(
            f"[CA][CLUSTER {cid}] ft_model_map KHÔNG có model cho cụm này -> bỏ qua."
        )
        return {}

    # Chuẩn bị fire_list cho cụm: dùng split='train'
    cluster_splits = build_fire_data_for_cluster(cid, min_burned=0)
    fire_list = cluster_splits.get("train", [])
    if not fire_list:
        print(f"[CA][CLUSTER {cid}] Không có fire TRAIN nào -> bỏ qua.")
        return {}

    # Precompute Ft_map, wind_proj cho cụm này (dùng cache)
    precompute_ft_and_wind_for_fire_list(
        fires=fire_list,
        ft_models=ft_model_map,
        patch_size=PATCH_SIZE,
        bs=1024,
    )

    study_name = f"ca_cluster_{cid:02d}"
    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
    )

    objective = make_objective_for_cluster(
        cluster_id=cid,
        fire_list=fire_list,
        ft_models=ft_model_map,
        direction=direction,
    )

    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    t1 = time.time()

    best_trial = study.best_trial
    best_params = best_trial.params
    best_value = float(best_trial.value)

    mean_score = best_trial.user_attrs.get("mean_score", best_value)
    mean_f2_final = best_trial.user_attrs.get("mean_f2_final", 0.0)
    mean_iou_final = best_trial.user_attrs.get("mean_iou_final", 0.0)
    mean_f2_seq = best_trial.user_attrs.get("mean_f2_seq", 0.0)
    mean_iou_seq = best_trial.user_attrs.get("mean_iou_seq", 0.0)
    mean_boundary = best_trial.user_attrs.get("mean_boundary", 0.0)
    n_fires = best_trial.user_attrs.get("n_fires", 0.0)

    print(f"[CA][CLUSTER {cid}] Done Optuna: best_value={best_value:.4f}")
    print(
        f"  mean_score={mean_score:.4f}, "
        f"mean_f2_final={mean_f2_final:.4f}, mean_f2_seq={mean_f2_seq:.4f}, "
        f"mean_iou_final={mean_iou_final:.4f}, mean_iou_seq={mean_iou_seq:.4f}"
    )
    print(f"  mean_boundary={mean_boundary:.2f}, n_fires={n_fires}")
    print(f"  best_params: {best_params}")
    print(f"  time={(t1 - t0):.1f}s")

    # Ghi ra JSON / CSV cho cụm này
    cluster_dir = CA_CLUSTER_RULE_ROOT / f"cluster_{cid:02d}"
    cluster_dir.mkdir(parents=True, exist_ok=True)

    best_json_path = cluster_dir / "best_ca_params.json"
    with best_json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "cluster_id": cid,
                "direction": direction,
                "objective": "mean_score",
                "best_value": best_value,
                "mean_score": float(mean_score),
                "best_params": best_params,
                "mean_f2_final": float(mean_f2_final),
                "mean_f2_seq": float(mean_f2_seq),
                "mean_iou_final": float(mean_iou_final),
                "mean_iou_seq": float(mean_iou_seq),
                "mean_boundary": float(mean_boundary),
                "n_fires": float(n_fires),
                "n_trials": int(len(study.trials)),
                "time_sec": float(t1 - t0),
                "created_at": datetime.utcnow().isoformat() + "Z",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[CA][CLUSTER {cid}] Lưu best_ca_params -> {best_json_path}")

    trials_df = study.trials_dataframe()
    trials_csv_path = cluster_dir / "optuna_trials.csv"
    trials_df.to_csv(trials_csv_path, index=False)
    print(f"[CA][CLUSTER {cid}] Lưu optuna_trials -> {trials_csv_path}")

    record = {
        "cluster_id": cid,
        "best_value": best_value,
        "mean_score": float(mean_score),
        "mean_f2_final": float(mean_f2_final),
        "mean_f2_seq": float(mean_f2_seq),
        "mean_iou_final": float(mean_iou_final),
        "mean_iou_seq": float(mean_iou_seq),
        "mean_boundary": float(mean_boundary),
        "n_fires": float(n_fires),
        "n_trials": int(len(study.trials)),
        "time_sec": float(t1 - t0),
        **{f"param_{k}": v for k, v in best_params.items()},
    }

    return record
