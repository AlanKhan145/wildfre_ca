#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pipeline theo CỤM cho Wildfire – Ft-Transformer + CA-Transformer.

For mỗi cluster_id thuộc split='train':
    1) Train Ft-Transformer cho cụm đó (có resume / skip nếu đã train).
    2) Đánh giá Ft_map full-image trên TẤT CẢ TRAIN fires của cụm:
        - Suy luận Ft_map toàn ảnh cho từng fire train.
        - (Tuỳ chọn) Optuna tối ưu theta_ft theo F2_cluster (gộp TP/FP/FN).
        - Lưu per-fire metrics + summary per-cluster vào:
              CA_CLUSTER_RULE_ROOT/cluster_{cid}/ft_map_eval/
    3) Load Ft-model map chỉ chứa cụm đó.
    4) Tối ưu CA-Transformer cho cụm đó (Optuna, CA mới):
        - Dùng TẤT CẢ các vụ cháy split='train' trong cụm.
        - Hàm mục tiêu dựa trên F2/IoU theo chuỗi thời gian + khung cuối.
        - Lưu best params + metric trung bình lên JSON/CSV.
        - Log summary kết quả CA lên WandB.
    5) Gom kết quả CA của các cụm vào 1 summary CSV global.
       (và gom luôn summary Ft full-image nếu cần).

Chạy:
    python -m wildfire_ca.cluster_pipeline
hoặc:
    python wildfire_ca/cluster_pipeline.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import wandb

from config import (
    DEVICE,
    FT_ROOT,
    FT_SUMMARY_CSV,
    CA_CLUSTER_RULE_ROOT,
    WANDB_PROJECT,
    EXPERIMENT_NAME,
    N_TRIALS_CA_CLUSTER,
)

# Ft-module
from ft_module.dataset import discover_clusters_for_split
from ft_module.train_all import (
    train_ft_for_one_cluster,
    save_cluster_summary_map,
)
from ft_module.inference import load_ft_model_map
from ft_module.ft_full_eval import eval_ft_for_cluster_train_fires

# CA-module 
from ca_module.optuna_ca import optimize_ca_for_one_cluster


# ======================================================================
#  UTILS: ĐỌC SUMMARY Ft HIỆN CÓ (RESUME)
# ======================================================================


def _load_existing_ft_summary() -> Dict[int, Dict[str, Any]]:
    """
    Đọc summary Ft hiện có (FT_SUMMARY_CSV) -> dict {cluster_id: row_dict}.
    Dùng cho resume / skip training Ft.
    """
    summary_path = FT_SUMMARY_CSV
    existing: Dict[int, Dict[str, Any]] = {}

    if summary_path.is_file():
        try:
            df = pd.read_csv(summary_path)
            if "cluster_id" in df.columns:
                for _, row in df.iterrows():
                    cid = int(row["cluster_id"])
                    existing[cid] = row.to_dict()
            print(
                f"[FT][RESUME] Đã đọc summary Ft cũ từ {summary_path} "
                f"(có {len(existing)} cụm)."
            )
        except Exception as e:
            print(
                f"[FT][RESUME] Không đọc được summary Ft cũ ({summary_path}), bỏ qua. "
                f"Err = {e}"
            )
    else:
        print(f"[FT][RESUME] Chưa có FT_SUMMARY_CSV: {summary_path}")

    return existing


# ======================================================================
#  UTILS: LOG CA SUMMARY LÊN WANDB
# ======================================================================


def _log_ca_summary_to_wandb(cluster_id: int, ca_summary: Dict[str, Any]) -> None:
    """
    Log summary CA của một cụm lên WandB.

    Mỗi cụm = 1 run riêng:
      - name: ca_cluster_{cid:02d}
      - group: EXPERIMENT_NAME + "_ca" (nếu có)
      - config: thông tin cluster + số trial + best params
      - metrics: chính là ca_summary (mean_f2_final, mean_f2_seq, v.v.)
    """
    if not WANDB_PROJECT:
        # Nếu không cấu hình project thì thôi không log.
        print(
            f"[WandB][Cluster {cluster_id:02d}] WANDB_PROJECT trống -> bỏ qua log CA."
        )
        return

    cfg: Dict[str, Any] = {
        "cluster_id": cluster_id,
        "n_fires": ca_summary.get("n_fires", 0),
        "n_trials": ca_summary.get("n_trials", N_TRIALS_CA_CLUSTER),
    }

    # Best params: các key param_* trong summary
    for k, v in ca_summary.items():
        if k.startswith("param_"):
            cfg[k] = v

    group_name = f"{EXPERIMENT_NAME}_ca" if EXPERIMENT_NAME else "ca_clusters"

    print(
        f"[WandB][Cluster {cluster_id:02d}] Đang log summary CA lên "
        f"project '{WANDB_PROJECT}'..."
    )

    run = wandb.init(
        project=WANDB_PROJECT,
        name=f"ca_cluster_{cluster_id:02d}",
        group=group_name,
        config=cfg,
        reinit=True,
    )

    # Log toàn bộ metric trong ca_summary
    run.log(ca_summary)
    run.finish()

    print(f"[WandB][Cluster {cluster_id:02d}] Đã log CA summary lên WandB.")


# ======================================================================
#  MAIN PIPELINE: Ft + Ft FULL-IMAGE + CA THEO CỤM
# ======================================================================


def run_ft_and_ca_per_cluster(
    n_epochs_ft: int = 100,
    patience_ft: int = 5,
    n_trials_ca: int = N_TRIALS_CA_CLUSTER,
) -> None:
    """
    Pipeline chính: train Ft + evaluate Ft full-image + optimize CA THEO TỪNG CỤM,
    sử dụng CA mới (temporal metrics) và log kết quả CA lên WandB.

    Parameters
    ----------
    n_epochs_ft : int
        Số epoch tối đa cho Ft-Transformer mỗi cụm.
    patience_ft : int
        Patience cho early stopping dựa trên F1.
    n_trials_ca : int
        Số trial Optuna để tối ưu CA cho mỗi cụm.
    """
    FT_ROOT.mkdir(parents=True, exist_ok=True)
    CA_CLUSTER_RULE_ROOT.mkdir(parents=True, exist_ok=True)

    # ----- 0) Load summary Ft hiện có để resume -----
    ft_summary_map: Dict[int, Dict[str, Any]] = _load_existing_ft_summary()

    # ----- 1) Lấy danh sách cụm có TRAIN fires từ event_split_csv -----
    train_clusters: List[int] = discover_clusters_for_split(split="train")
    if not train_clusters:
        print("[PIPELINE] Không có cụm nào thuộc split='train'. Dừng.")
        return

    print(f"[PIPELINE] Các cụm TRAIN sẽ xử lý tuần tự: {train_clusters}")

    # Tổng hợp kết quả CA mọi cụm
    ca_cluster_summaries: List[Dict[str, Any]] = []
    # Tổng hợp kết quả Ft full-image mọi cụm
    ft_full_cluster_summaries: List[Dict[str, Any]] = []

    # ----- 2) Vòng for từng cụm -----
    for cid in sorted(train_clusters):
        print("\n" + "#" * 80)
        print(f"[PIPELINE] BẮT ĐẦU CỤM {cid:02d}")
        print("#" * 80)

        # ----------------------------------------------------------
        # 2.1) TRAIN Ft-Transformer cho cụm này (có resume / skip)
        # ----------------------------------------------------------
        need_train_ft = True
        existing_row = ft_summary_map.get(cid)

        if existing_row is not None:
            ckpt_path = Path(str(existing_row.get("ckpt_path", ""))).expanduser()
            csv_path = Path(str(existing_row.get("csv_path", ""))).expanduser()
            if ckpt_path.is_file() and csv_path.is_file():
                status_old = str(existing_row.get("status", "ok")).lower()
                print(
                    f"[FT][Cluster {cid:02d}] ĐÃ CÓ Ft checkpoint & log "
                    f"(status={status_old}). Sẽ SKIP train Ft cho cụm này."
                )
                # Update status thành ok_skipped nếu trước đó là ok
                if status_old == "ok":
                    existing_row["status"] = "ok_skipped"
                else:
                    existing_row["status"] = "skipped"
                ft_summary_map[cid] = existing_row
                save_cluster_summary_map(ft_summary_map, FT_SUMMARY_CSV)
                need_train_ft = False
            else:
                print(
                    f"[FT][Cluster {cid:02d}] Summary Ft cũ có nhưng thiếu ckpt/log, "
                    "sẽ TRAIN lại Ft cho cụm này."
                )

        if need_train_ft:
            try:
                ckpt_path, log_csv, summary = train_ft_for_one_cluster(
                    cluster_id=cid,
                    exp_root=FT_ROOT,
                    n_epochs=n_epochs_ft,
                    patience=patience_ft,
                    use_wandb=True,
                    wandb_project=WANDB_PROJECT,
                    exp_name=EXPERIMENT_NAME,
                    snapshot_col="path",
                )
                summary = dict(summary)
                summary["cluster_id"] = cid
                summary["ckpt_path"] = str(ckpt_path)
                summary["csv_path"] = str(log_csv)
                summary["status"] = "ok"

                ft_summary_map[cid] = summary
                save_cluster_summary_map(ft_summary_map, FT_SUMMARY_CSV)

                print(
                    f"[FT][Cluster {cid:02d}] Train Ft HOÀN TẤT, lưu ckpt={ckpt_path}, "
                    f"log={log_csv}"
                )
            except Exception as e:
                print(f"[FT][Cluster {cid:02d}] LỖI khi train Ft: {e}")
                err_summary = {
                    "cluster_id": cid,
                    "ckpt_path": "",
                    "csv_path": "",
                    "status": "failed",
                    "error_msg": str(e),
                }
                # merge với row cũ nếu có
                ft_summary_map[cid] = {**(existing_row or {}), **err_summary}
                save_cluster_summary_map(ft_summary_map, FT_SUMMARY_CSV)
                # Không có Ft tốt -> bỏ qua toàn bộ phần sau (Ft-full-eval & CA)
                continue

        # Nếu sau bước trên status != "ok" thì thôi không tối ưu tiếp
        row_after = ft_summary_map.get(cid, {})
        if str(row_after.get("status", "")).lower() != "ok":
            print(
                f"[PIPELINE][Cluster {cid:02d}] Ft status != 'ok' "
                f"({row_after.get('status')}). BỎ QUA Ft-full-eval & tối ưu CA."
            )
            continue

        # ----------------------------------------------------------
        # 2.2) ĐÁNH GIÁ Ft-map FULL-IMAGE TRÊN TRAIN FIRES CỦA CỤM
        # ----------------------------------------------------------
        # Dùng hàm trong ft_module.ft_full_eval:
        #   - Tự load Ft model map (nếu ft_model_map=None).
        #   - Suy luận Ft_map toàn ảnh cho TẤT CẢ TRAIN fires trong cụm.
        #   - (Tuỳ chọn) Optuna tối ưu theta_ft theo F2_cluster.
        #   - Lưu kết quả vào:
        #         CA_CLUSTER_RULE_ROOT/cluster_{cid}/ft_map_eval/
        try:
            ft_full_summary = eval_ft_for_cluster_train_fires(
                cluster_id=cid,
                ft_model_map=None,      # để hàm tự load từ FT_SUMMARY_CSV
                use_optuna=True,        # tối ưu theta_ft theo F2_cluster
                n_trials=40,
                theta_ft=0.5,           # fallback nếu không dùng Optuna
                theta_min=0.05,
                theta_max=0.95,
            )
            if ft_full_summary is not None:
                ft_full_cluster_summaries.append(ft_full_summary)
        except Exception as e:
            print(
                f"[PIPELINE][Cluster {cid:02d}] LỖI khi eval Ft full-image: {e}. "
                "Tiếp tục sang tối ưu CA."
            )

        # ----------------------------------------------------------
        # 2.3) LOAD Ft-model map CHỈ CHỨA cụm này (cho CA)
        # ----------------------------------------------------------
        print(
            f"[PIPELINE][Cluster {cid:02d}] Load Ft-model cho cụm này để dùng cho CA..."
        )
        ft_model_map = load_ft_model_map(
            summary_csv=FT_SUMMARY_CSV,
            device=DEVICE,
            clusters=[cid],  # CHỈ load model cho cụm này
            verbose=True,
        )

        if cid not in ft_model_map:
            print(
                f"[PIPELINE][Cluster {cid:02d}] Không load được Ft-model từ summary. "
                "Bỏ qua tối ưu CA."
            )
            continue

        # ----------------------------------------------------------
        # 2.4) TỐI ƯU CA-TRANSFORMER CHO CỤM NÀY (CA mới)
        # ----------------------------------------------------------
        ca_summary = optimize_ca_for_one_cluster(
            cid=cid,
            ft_model_map=ft_model_map,
            n_trials=n_trials_ca,
        )

        if ca_summary:
            ca_cluster_summaries.append(ca_summary)
            # Log lên WandB
            _log_ca_summary_to_wandb(cluster_id=cid, ca_summary=ca_summary)

        print(f"[PIPELINE] HOÀN TẤT CỤM {cid:02d}")

    # ----- 3) GOM SUMMARY CA MỌI CỤM -----
    if ca_cluster_summaries:
        df_ca = pd.DataFrame(ca_cluster_summaries)
        df_ca = df_ca.sort_values("cluster_id")
        out_csv = CA_CLUSTER_RULE_ROOT / "cluster_ca_summary_all_clusters.csv"
        df_ca.to_csv(out_csv, index=False)

        print("\n===== GLOBAL CA SUMMARY (TỪNG CỤM) =====")
        print(df_ca)
        print(f"\n[PIPELINE] Đã lưu global CA summary -> {out_csv}")
    else:
        print("\n[PIPELINE] Không có cụm nào tối ưu CA thành công.")

    # ----- 4) GOM SUMMARY Ft FULL-IMAGE MỌI CỤM -----
    if ft_full_cluster_summaries:
        df_ft_full = pd.DataFrame(ft_full_cluster_summaries)
        df_ft_full = df_ft_full.sort_values("cluster_id")
        out_ft_csv = (
            CA_CLUSTER_RULE_ROOT
            / "ft_full_train_cluster_summary_all_clusters.csv"
        )
        df_ft_full.to_csv(out_ft_csv, index=False)

        print("\n===== GLOBAL Ft FULL-IMAGE TRAIN SUMMARY (TỪNG CỤM) =====")
        print(df_ft_full)
        print(
            f"\n[PIPELINE] Đã lưu global Ft full-image summary -> {out_ft_csv}"
        )
    else:
        print("\n[PIPELINE] Không có cụm nào eval Ft full-image thành công.")


# ======================================================================
#  ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run_ft_and_ca_per_cluster()
