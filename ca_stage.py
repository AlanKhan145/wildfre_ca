# wildfire_ca/ca_stage.py
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CA STAGE – PARAM MODEL (mỗi fire 1 bộ tham số CA)

Ý tưởng:
- Mỗi fire có 1 vector meta-feature (cluster, quy mô cháy, địa hình, NDVI, gió, Ft_map,...).
- Mô hình CAParamNet dự đoán bộ tham số CA trong khoảng [low, high] (CA_PARAM_SPECS).
- Dùng bộ tham số đó để chạy Transformer-CA và đánh giá lan truyền (F2/IoU) theo
  CẢ QUÁ TRÌNH và tại frame cuối.

File này cung cấp hàm:

    run_ca_stage(ft_model_map: Dict[int, Any]) -> None

để gọi từ main.py (STEP 4).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import wandb

from config import (
    DEVICE,
    CA_CLUSTER_RULE_ROOT,
    WANDB_PROJECT,
    EXPERIMENT_NAME,
    CA_PARAM_MODEL_PATH,
    FT_SUMMARY_CSV,
)

from ft_module.dataset import load_event_split_table

from ca_module import (
    # data
    FireCAData,
    build_fire_data_for_cluster,
    # Ft & wind
    FT_MAP_CACHE,
    WIND_PROJ_CACHE,
    precompute_ft_and_wind_for_fire_list,
    # Metrics
    scores_pos_heavy,
    boundary_length,
    # Param model
    CAParamNet,
    build_meta_features_for_fire,
    run_ca_with_param_model,
)


# ======================================================================
#  HỖ TRỢ: TÍNH METRICS CHO 1 DANH SÁCH FIRE VỚI PARAM-MODEL
# ======================================================================

def evaluate_split_with_param_model(
    fires: List[FireCAData],
    split: str,
    cid: int,
    param_model: CAParamNet,
    device: torch.device,
    ft_model_map: Dict[int, Any],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Chạy CA-Transformer cho tất cả fire trong danh sách `fires`,
    mỗi fire dùng tham số CA riêng do `param_model` dự đoán.

    ĐÁNH GIÁ THEO THỜI GIAN:

    Với mỗi fire:
        - pred_seq: [T,H,W] xác suất active_fire theo ngày (0..1)
        - Tính:
            + F2_final, IoU_final   : frame cuối (t = T-1)
            + F2_temporal, IoU_temporal:
                  trung bình F2/IoU các frame t=1..T-1 (bỏ frame 0)
            + F2_union, IoU_union   : trên union toàn bộ chuỗi
            + boundary_union        : boundary length của union dự đoán.

    Trả về:
        - df_metrics: metrics per-fire
        - summary: dict trung bình các metric (suffix _mean).
    """
    records: List[Dict[str, Any]] = []

    if not fires:
        return pd.DataFrame(), {}

    for fire in fires:
        # --------------------------------------------------
        # 1) Chạy CA-Transformer với tham số do param-model dự đoán
        # --------------------------------------------------
        pred_seq, FIN, ca_params = run_ca_with_param_model(
            fire=fire,
            model=param_model,
            device=device,
            ft_models=ft_model_map,
        )
        # GT theo thời gian
        gt_seq = fire.fire_seq.astype(np.float32)  # [T_gt,H,W]
        T_gt, H, W = gt_seq.shape

        # Căn chỉnh trục thời gian nếu lệch
        if pred_seq.shape[0] != T_gt:
            idx = np.linspace(0, pred_seq.shape[0] - 1, num=T_gt)
            idx_int = np.rint(idx).astype(int)
            idx_int = np.clip(idx_int, 0, pred_seq.shape[0] - 1)
            pred_seq = pred_seq[idx_int]

        # --------------------------------------------------
        # 2) Metric FRAME CUỐI
        # --------------------------------------------------
        gt_final = gt_seq[-1]
        pred_final = pred_seq[-1]

        m_final = scores_pos_heavy(gt_final, pred_final, thr=0.5)
        f2_final = float(m_final["f2"])
        iou_final = float(m_final["iou"])
        f1_final = float(m_final["f1"])
        prec_final = float(m_final["precision"])
        rec_final = float(m_final["recall"])
        acc_final = float(m_final["acc"])

        # --------------------------------------------------
        # 3) Metric THEO THỜI GIAN (từ 1..T-1)
        # --------------------------------------------------
        f2_ts: List[float] = []
        iou_ts: List[float] = []
        if T_gt > 1:
            for t in range(1, T_gt):
                m_t = scores_pos_heavy(gt_seq[t], pred_seq[t], thr=0.5)
                f2_ts.append(float(m_t["f2"]))
                iou_ts.append(float(m_t["iou"]))
            f2_temporal = float(np.mean(f2_ts)) if f2_ts else f2_final
            iou_temporal = float(np.mean(iou_ts)) if iou_ts else iou_final
        else:
            f2_temporal = f2_final
            iou_temporal = iou_final

        # --------------------------------------------------
        # 4) Metric trên UNION toàn bộ chuỗi
        # --------------------------------------------------
        gt_union = (gt_seq > 0.5).any(axis=0).astype(np.uint8)
        pred_union = (pred_seq > 0.5).any(axis=0).astype(np.uint8)

        m_union = scores_pos_heavy(gt_union, pred_union, thr=0.5)
        f2_union = float(m_union["f2"])
        iou_union = float(m_union["iou"])

        bd_union = float(boundary_length(pred_union))

        # --------------------------------------------------
        # 5) Ghi record per-fire
        # --------------------------------------------------
        rec: Dict[str, Any] = {
            "year": int(getattr(fire, "year", -1)),
            "fire_id": str(getattr(fire, "fire_id", "")),
            "cluster_id": int(cid),
            "split": split,
            "T_gt": int(T_gt),
            "burned_true_final": float(gt_final.sum()),
            "burned_pred_final": float(pred_final.sum()),
            "burned_true_union": float(gt_union.sum()),
            "burned_pred_union": float(pred_union.sum()),
            # final-frame metrics
            "f1_final": f1_final,
            "f2_final": f2_final,
            "iou_final": iou_final,
            "precision_final": prec_final,
            "recall_final": rec_final,
            "acc_final": acc_final,
            # temporal mean metrics
            "f2_temporal": f2_temporal,
            "iou_temporal": iou_temporal,
            # union metrics + boundary
            "f2_union": f2_union,
            "iou_union": iou_union,
            "boundary_union": bd_union,
        }

        # (Optional) log thêm tham số CA cho từng fire
        for k, v in ca_params.items():
            rec[f"param_{k}"] = float(v)

        records.append(rec)

    df = pd.DataFrame(records)

    # ------------------------------------------------------
    # 6) Summary (mean các metric chính)
    # ------------------------------------------------------
    summary: Dict[str, float] = {}
    # Các metric muốn tổng hợp
    metric_cols = [
        "f1_final",
        "f2_final",
        "iou_final",
        "precision_final",
        "recall_final",
        "acc_final",
        "f2_temporal",
        "iou_temporal",
        "f2_union",
        "iou_union",
        "boundary_union",
    ]
    for key in metric_cols:
        if key in df.columns:
            summary[f"{key}_mean"] = float(df[key].mean())

    return df, summary


# ======================================================================
#  MAIN PIPELINE – CA-PARAM MODEL
# ======================================================================

def run_ca_stage(ft_model_map: Dict[int, Any]) -> None:
    """
    Stage CA sử dụng CAParamNet:
    - Phải truyền vào ft_model_map (Ft-Transformer per cluster) từ STEP 2.
    - Dùng event_split_csv để lấy danh sách cụm & fire.
    """
    print("\n===== CA STAGE – PARAM MODEL (mỗi fire 1 bộ tham số) =====")

    # ----------------- Kiểm tra Ft-model map -----------------
    if not ft_model_map:
        print("[CA][ERROR] ft_model_map rỗng -> không thể chạy CA stage.")
        print("            Hãy kiểm tra STEP 1 & STEP 2 (train / load Ft).")
        return

    print(f"[CA][INFO] Số cụm có Ft-model: {len(ft_model_map)}")

    # ----------------- Xác định các cụm cần chạy CA ---------
    ev_df = load_event_split_table()
    if "cluster_id" not in ev_df.columns or "split" not in ev_df.columns:
        raise RuntimeError(
            "event_split_csv phải có cột 'cluster_id' và 'split'. "
            f"Các cột hiện tại: {list(ev_df.columns)}"
        )

    train_clusters = sorted(
        ev_df.loc[ev_df["split"] == "train", "cluster_id"].unique().tolist()
    )
    print(f"[CA][INFO] Các cụm TRAIN (từ event_split_csv): {train_clusters}")

    # Giữ lại những cụm có Ft-model
    train_clusters = [cid for cid in train_clusters if cid in ft_model_map]
    print(f"[CA][INFO] Các cụm thực sự chạy CA (có Ft-model): {train_clusters}")

    if not train_clusters:
        print("[CA][WARN] Không có cụm nào vừa có fire TRAIN vừa có Ft-model.")
        return

    # ----------------- Load mô hình tham số CA ------------------
    if CA_PARAM_MODEL_PATH is None or not Path(CA_PARAM_MODEL_PATH).is_file():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint CAParamNet tại: {CA_PARAM_MODEL_PATH}"
        )

    # Tạm thời build 1 Fire để biết kích thước meta-feature
    first_cid = train_clusters[0]
    temp_fires = build_fire_data_for_cluster(first_cid, min_burned=0)["train"]
    if not temp_fires:
        raise RuntimeError(
            "Không có fire TRAIN nào trong cụm đầu tiên để suy ra in_dim meta-feature."
        )
    sample_feat = build_meta_features_for_fire(temp_fires[0])
    in_dim = int(sample_feat.shape[0])
    print(f"[CA][INFO] Meta-feature dim = {in_dim}")

    param_model = CAParamNet(in_dim=in_dim)
    ckpt = torch.load(CA_PARAM_MODEL_PATH, map_location="cpu")
    # ckpt được giả định là state_dict (nếu là dict phức tạp thì chỉnh lại cho phù hợp)
    param_model.load_state_dict(ckpt)
    param_model.to(DEVICE)
    print(f"[CA][OK] Load CAParamNet từ {CA_PARAM_MODEL_PATH}")

    # ----------------- WandB (tuỳ chọn) -------------------------
    wandb_enabled = os.environ.get("WANDB_MODE", "disabled") != "disabled"

    # ----------------- Chạy từng cụm ----------------------------
    cluster_summary_records: List[Dict[str, Any]] = []

    for cid in train_clusters:
        print("\n" + "=" * 80)
        print(f"[CA][CLUSTER {cid:02d}] Chuẩn bị dữ liệu & chạy CA với param-model")
        print("=" * 80)

        if cid not in ft_model_map:
            print(
                f"[CA][WARN][CLUSTER {cid:02d}] Không có Ft-model -> BỎ QUA cụm."
            )
            continue

        # Data cho cụm này
        cluster_fires = build_fire_data_for_cluster(cid, min_burned=0)
        train_fires = cluster_fires["train"]
        val_fires = cluster_fires["val"]
        test_fires = cluster_fires["test"]

        n_tr, n_vl, n_ts = len(train_fires), len(val_fires), len(test_fires)
        print(f"[CA][INFO][CLUSTER {cid:02d}] train={n_tr}, val={n_vl}, test={n_ts}")
        if n_tr == 0 and n_vl == 0 and n_ts == 0:
            print(f"[CA][CLUSTER {cid:02d}] Không có fire nào -> bỏ qua.")
            continue

        # Reset cache Ft-map & gió
        FT_MAP_CACHE.clear()
        WIND_PROJ_CACHE.clear()

        # Precompute Ft-map & wind cho tất cả fire trong cụm
        all_fires_cluster: List[FireCAData] = train_fires + val_fires + test_fires
        precompute_ft_and_wind_for_fire_list(all_fires_cluster, ft_model_map)

        # Thư mục lưu kết quả
        cluster_dir = CA_CLUSTER_RULE_ROOT / f"cluster_{cid:02d}"
        cluster_dir.mkdir(parents=True, exist_ok=True)

        # WandB run cho cụm
        wandb_run = None
        if wandb_enabled:
            wandb_run = wandb.init(
                project=WANDB_PROJECT,
                name=f"{EXPERIMENT_NAME}_cluster{cid:02d}_CAParam",
                group="CA_ParamModel",
                config={
                    "cluster_id": cid,
                    "stage": "CA-ParamModel",
                    "in_dim_meta": in_dim,
                    "ft_summary_csv": str(FT_SUMMARY_CSV),
                },
                reinit=True,
            )

        # ----------- Evaluate train / val / test với param-model ----------
        metrics_train, summary_train = evaluate_split_with_param_model(
            train_fires, "train", cid, param_model, DEVICE, ft_model_map
        )
        metrics_val, summary_val = evaluate_split_with_param_model(
            val_fires, "val", cid, param_model, DEVICE, ft_model_map
        )
        metrics_test, summary_test = evaluate_split_with_param_model(
            test_fires, "test", cid, param_model, DEVICE, ft_model_map
        )

        if not metrics_train.empty:
            metrics_train.to_csv(
                cluster_dir / "metrics_param_model_train.csv", index=False
            )
        if not metrics_val.empty:
            metrics_val.to_csv(
                cluster_dir / "metrics_param_model_val.csv", index=False
            )
        if not metrics_test.empty:
            metrics_test.to_csv(
                cluster_dir / "metrics_param_model_test.csv", index=False
            )

        # Gộp summary cho cụm
        rec: Dict[str, Any] = {
            "cluster_id": cid,
            "n_train_fire": n_tr,
            "n_val_fire": n_vl,
            "n_test_fire": n_ts,
        }
        for prefix, summ in [
            ("train", summary_train),
            ("val", summary_val),
            ("test", summary_test),
        ]:
            for k, v in summ.items():
                rec[f"{prefix}_{k}"] = float(v)

        cluster_summary_records.append(rec)

        # Log WandB
        if wandb_run is not None:
            log_data: Dict[str, Any] = rec.copy()
            if not metrics_train.empty:
                wandb_run.log(
                    {"metrics_train_table": wandb.Table(dataframe=metrics_train)}
                )
            if not metrics_val.empty:
                wandb_run.log(
                    {"metrics_val_table": wandb.Table(dataframe=metrics_val)}
                )
            if not metrics_test.empty:
                wandb_run.log(
                    {"metrics_test_table": wandb.Table(dataframe=metrics_test)}
                )
            wandb_run.log(log_data)
            wandb_run.finish()

    # ----------------- Lưu summary toàn bộ cụm --------------------------
    if cluster_summary_records:
        df_cluster_summary = pd.DataFrame(cluster_summary_records)
        df_cluster_summary = df_cluster_summary.sort_values("cluster_id")

        summary_csv = CA_CLUSTER_RULE_ROOT / "cluster_ca_param_model_summary.csv"
        df_cluster_summary.to_csv(summary_csv, index=False)

        print("\n===== TỔNG KẾT CA-PARAM MODEL THEO CỤM =====")
        print(df_cluster_summary)
        print(f"\n[CA][OK] Lưu tổng kết tại: {summary_csv}")
    else:
        print("\n[CA][WARN] Không có cụm nào được đánh giá CA-param-model.")


if __name__ == "__main__":
    # Optional: chạy trực tiếp ca_stage.py
    from ft_stage import build_ft_models_for_clusters  # tránh import vòng

    if not FT_SUMMARY_CSV.is_file():
        print(
            f"[CA][ERROR] Không tìm thấy FT_SUMMARY_CSV: {FT_SUMMARY_CSV}. "
            "Không thể load Ft-models."
        )
    else:
        ft_model_map_cli = build_ft_models_for_clusters(summary_csv=FT_SUMMARY_CSV)
        run_ca_stage(ft_model_map=ft_model_map_cli)
