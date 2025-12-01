# ft_module/ft_full_eval.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import optuna

from config import CA_CLUSTER_RULE_ROOT, RANDOM_STATE, FT_SUMMARY_CSV, DEVICE
from ft_module.inference import load_ft_model_map
from ft_module.model import PatchTransformer


# ======================================================================
#  F_beta từ confusion + cluster-level F2
# ======================================================================


def _f_beta_from_confusion(
    tp: int,
    fp: int,
    fn: int,
    beta: float = 2.0,
    eps: float = 1e-8,
) -> float:
    """
    F_beta = (1 + beta^2) * TP / ((1 + beta^2) * TP + beta^2 * FN + FP)
    """
    beta2 = beta * beta
    denom = (1.0 + beta2) * tp + beta2 * fn + fp
    if denom <= eps:
        return 0.0
    return float((1.0 + beta2) * tp / denom)


def _cluster_F2_from_df(df: pd.DataFrame, beta: float = 2.0) -> float:
    """
    Tính F_beta cho toàn cụm từ DataFrame per-fire có TP/FP/FN.
    """
    if df.empty:
        return 0.0

    if {"TP", "FP", "FN"}.issubset(df.columns):
        tp = int(df["TP"].sum())
        fp = int(df["FP"].sum())
        fn = int(df["FN"].sum())
        return _f_beta_from_confusion(tp, fp, fn, beta=beta)

    if "F2" in df.columns:
        return float(df["F2"].mean())

    return 0.0


# ======================================================================
#  EVALUATE Ft_map FULL-IMAGE FOR A LIST OF FIRES (1 THETA)
# ======================================================================


def evaluate_ft_map_for_fires(
    fires: List["FireCAData"],
    theta_ft: float = 0.5,
) -> pd.DataFrame:
    """
    Tính metrics Ft_map vs GT_final cho danh sách FireCAData với ngưỡng theta_ft.

    Yêu cầu:
      - FT_MAP_CACHE đã được fill trước đó bởi precompute_ft_and_wind_for_fire_list.
      - Key trong FT_MAP_CACHE: (year, fire_id).

    Returns
    -------
    df : pd.DataFrame
        Mỗi dòng = 1 fire, gồm:
            cluster_id, year, fire_id, pixels_gt,
            TP, FP, FN, TN,
            F1, IoU, F2, Tversky, Precision, Recall, theta_ft
    """
    # import lazy để tránh circular import khi load module
    from ca_module import FT_MAP_CACHE, scores_pos_heavy

    rows: List[Dict[str, Any]] = []

    if not fires:
        return pd.DataFrame()

    for fire in fires:
        key = (fire.year, fire.fire_id)

        if key not in FT_MAP_CACHE:
            print(
                f"[Ft-full-eval][WARN] Ft_map missing in cache for fire "
                f"{fire.year}/{fire.fire_id} (cluster={fire.cluster_id}). Skip."
            )
            continue

        Ft_map = FT_MAP_CACHE[key]  # [H, W] hoặc [H, W, 1]

        # Đảm bảo shape về [H, W]
        if Ft_map.ndim == 3 and Ft_map.shape[-1] == 1:
            Ft_map = Ft_map[..., 0]

        # Binarize theo ngưỡng theta_ft
        pred = (Ft_map >= theta_ft).astype(np.uint8)

        gt = fire.gt_final
        if gt is None:
            print(
                f"[Ft-full-eval][WARN] gt_final is None for fire "
                f"{fire.year}/{fire.fire_id}. Skip."
            )
            continue

        if gt.shape != pred.shape:
            print(
                f"[Ft-full-eval][WARN] Shape mismatch Ft_map vs gt_final for fire "
                f"{fire.year}/{fire.fire_id}. pred={pred.shape}, gt={gt.shape}. "
                "Skip."
            )
            continue

        # Confusion matrix
        tp = int(((pred == 1) & (gt == 1)).sum())
        fp = int(((pred == 1) & (gt == 0)).sum())
        fn = int(((pred == 0) & (gt == 1)).sum())
        tn = int(((pred == 0) & (gt == 0)).sum())
        pixels_gt = int(gt.sum())

        # Metrics chi tiết
        metrics = scores_pos_heavy(pred, gt)
        F1 = float(metrics.get("F1", np.nan))
        IoU = float(metrics.get("IoU", np.nan))
        F2 = float(metrics.get("F2", np.nan))
        Tv = float(metrics.get("Tversky", np.nan))
        Prec = float(metrics.get("Precision", np.nan))
        Rec = float(metrics.get("Recall", np.nan))

        rows.append(
            {
                "cluster_id": int(fire.cluster_id),
                "year": int(fire.year),
                "fire_id": str(fire.fire_id),
                "pixels_gt": pixels_gt,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "F1": F1,
                "IoU": IoU,
                "F2": F2,
                "Tversky": Tv,
                "Precision": Prec,
                "Recall": Rec,
                "theta_ft": float(theta_ft),
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.sort_values(["cluster_id", "year", "fire_id"]).reset_index(drop=True)
    return df


# ======================================================================
#  OPTUNA: TỐI ƯU THETA_FT TOÀN CỤM (TRAIN FIRES)
# ======================================================================


def _optimize_theta_ft_for_cluster(
    fires: List["FireCAData"],
    theta_min: float = 0.05,
    theta_max: float = 0.95,
    n_trials: int = 40,
    beta: float = 2.0,
) -> Tuple[float, float, Optional[optuna.Study]]:
    """
    Dùng Optuna để tìm theta_ft tốt nhất cho một cụm, tối ưu F_beta (mặc định F2).

    Giả định:
    - Ft_map cho tất cả fires trong `fires` đã có sẵn trong FT_MAP_CACHE.
    """
    if not fires:
        return 0.5, 0.0, None

    def objective(trial: optuna.Trial) -> float:
        theta = trial.suggest_float("theta_ft", theta_min, theta_max)
        df = evaluate_ft_map_for_fires(fires, theta_ft=theta)
        if df.empty:
            score = 0.0
        else:
            score = _cluster_F2_from_df(df, beta=beta)
        trial.set_user_attr("F_beta", score)
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_theta = float(study.best_params["theta_ft"])
    best_score = float(study.best_value)

    print(
        f"[Ft-full-eval][Optuna] best_theta_ft={best_theta:.3f}, "
        f"best_F{beta:.0f}={best_score:.4f}"
    )

    return best_theta, best_score, study


# ======================================================================
#  MAIN: EVAL Ft FULL-IMAGE CHO TRAIN FIRES CỦA 1 CỤM
# ======================================================================


def eval_ft_for_cluster_train_fires(
    cluster_id: int,
    ft_model_map: Optional[Dict[int, PatchTransformer]] = None,
    use_optuna: bool = True,
    n_trials: int = 40,
    theta_ft: float = 0.5,
    theta_min: float = 0.05,
    theta_max: float = 0.95,
) -> Dict[str, Any]:
    """
    Evaluate Ft_map (full-image) cho TẤT CẢ TRAIN fires của 1 cụm.

    Steps:
      - Build FireCAData cho cụm (split='train').
      - Dùng Ft-model tương ứng để infer Ft_map toàn ảnh cho từng fire.
      - (Tuỳ chọn) Optuna tìm theta_ft tối ưu F2_cluster trên tập train.
      - Tính metrics per-fire + summary per-cluster.
      - Lưu:
          CA_CLUSTER_RULE_ROOT/cluster_{cid}/ft_map_eval/metrics_ft_map_train.csv
          CA_CLUSTER_RULE_ROOT/cluster_{cid}/ft_map_eval/ft_map_train_cluster_summary.csv
          (và ft_map_theta_optuna_trials.csv nếu dùng Optuna).
    """
    # import lazy để tránh circular
    from ca_module import (
        FireCAData,
        build_fire_data_for_cluster,
        FT_MAP_CACHE,
        precompute_ft_and_wind_for_fire_list,
    )

    CA_CLUSTER_RULE_ROOT.mkdir(parents=True, exist_ok=True)

    # ----- load Ft model nếu chưa truyền vào -----
    if ft_model_map is None:
        ft_model_map = load_ft_model_map(
            summary_csv=FT_SUMMARY_CSV,
            device=DEVICE,
            clusters=[cluster_id],
            verbose=True,
        )

    if cluster_id not in ft_model_map:
        raise RuntimeError(
            f"[Ft-full-eval] Ft model for cluster {cluster_id} is not available."
        )

    print(
        f"[Ft-full-eval][Cluster {cluster_id:02d}] "
        f"Evaluating Ft_map on TRAIN fires (full image)..."
    )

    # ----- 1) Build FireCAData cho cụm -----
    cluster_fires = build_fire_data_for_cluster(cluster_id, min_burned=0)
    train_fires: List[FireCAData] = cluster_fires["train"]
    n_tr = len(train_fires)
    print(
        f"[Ft-full-eval][Cluster {cluster_id:02d}] "
        f"Number of TRAIN fires: {n_tr}"
    )
    if n_tr == 0:
        raise RuntimeError(
            f"[Ft-full-eval][Cluster {cluster_id:02d}] No TRAIN fires to evaluate."
        )

    # ----- 2) Chuẩn bị thư mục output -----
    cluster_dir = CA_CLUSTER_RULE_ROOT / f"cluster_{cluster_id:02d}"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    ft_eval_dir = cluster_dir / "ft_map_eval"
    ft_eval_dir.mkdir(parents=True, exist_ok=True)

    # ----- 3) Infer Ft_map cho tất cả TRAIN fires -----
    FT_MAP_CACHE.clear()
    print(
        f"[Ft-full-eval][Cluster {cluster_id:02d}] "
        f"Inferring Ft_map for {n_tr} TRAIN fires..."
    )
    precompute_ft_and_wind_for_fire_list(train_fires, ft_model_map)

    # ----- 4) Tối ưu theta_ft bằng Optuna (nếu bật) -----
    if use_optuna:
        print(
            f"[Ft-full-eval][Cluster {cluster_id:02d}] "
            f"Optimizing theta_ft via Optuna..."
        )
        best_theta, best_F2_cluster, study = _optimize_theta_ft_for_cluster(
            fires=train_fires,
            theta_min=theta_min,
            theta_max=theta_max,
            n_trials=n_trials,
            beta=2.0,
        )
        theta_use = best_theta

        # Lưu lịch sử trial
        if study is not None:
            trial_rows = []
            for tr in study.trials:
                trial_rows.append(
                    {
                        "trial": tr.number,
                        "theta_ft": tr.params.get("theta_ft", np.nan),
                        "value": float(tr.value) if tr.value is not None else np.nan,
                        "F_beta": float(tr.user_attrs.get("F_beta", np.nan)),
                        "state": str(tr.state),
                    }
                )
            df_trials = pd.DataFrame(trial_rows)
            trials_csv = ft_eval_dir / "ft_map_theta_optuna_trials.csv"
            df_trials.to_csv(trials_csv, index=False)
            print(
                f"[Ft-full-eval][Cluster {cluster_id:02d}] "
                f"Saved Optuna trial history -> {trials_csv}"
            )
    else:
        best_theta = theta_ft
        best_F2_cluster = float("nan")
        theta_use = theta_ft
        print(
            f"[Ft-full-eval][Cluster {cluster_id:02d}] "
            f"Optuna OFF -> using fixed theta_ft={theta_use:.3f}"
        )

    # ----- 5) Đánh giá Ft_map với theta_use -----
    print(
        f"[Ft-full-eval][Cluster {cluster_id:02d}] "
        f"Evaluating Ft_map vs GT_final (theta_ft={theta_use:.3f})..."
    )
    df_ft = evaluate_ft_map_for_fires(train_fires, theta_ft=theta_use)
    if df_ft.empty:
        raise RuntimeError(
            f"[Ft-full-eval][Cluster {cluster_id:02d}] "
            "df_ft is empty; no metrics could be computed."
        )

    # In per-fire
    df_print = df_ft.sort_values(["year", "fire_id"]).reset_index(drop=True)
    print(
        f"\n[Ft-full-eval][Cluster {cluster_id:02d}] "
        f"Per-fire metrics (TRAIN, theta_ft={theta_use:.3f}):"
    )
    for _, row in df_print.iterrows():
        print(
            "  - Fire {year}/{fire_id} | pixels_gt={px} | "
            "TP={TP}, FP={FP}, FN={FN} | "
            "F1={F1:.4f}, IoU={IoU:.4f}, F2={F2:.4f}, Tv={Tv:.4f}".format(
                year=int(row["year"]),
                fire_id=str(row["fire_id"]),
                px=int(row["pixels_gt"]),
                TP=int(row["TP"]),
                FP=int(row["FP"]),
                FN=int(row["FN"]),
                F1=float(row["F1"]),
                IoU=float(row["IoU"]),
                F2=float(row["F2"]),
                Tv=float(row["Tversky"]),
            )
        )

    # Lưu per-fire metrics
    out_csv_cluster = ft_eval_dir / "metrics_ft_map_train.csv"
    df_ft.to_csv(out_csv_cluster, index=False)
    print(
        f"[Ft-full-eval][Cluster {cluster_id:02d}] "
        f"Saved TRAIN Ft_map metrics -> {out_csv_cluster}"
    )

    # ----- 6) Summary per-cluster -----
    F1_mean = float(df_ft["F1"].mean())
    IoU_mean = float(df_ft["IoU"].mean())
    F2_mean = float(df_ft["F2"].mean())
    Tv_mean = float(df_ft["Tversky"].mean())
    F2_cluster = _cluster_F2_from_df(df_ft, beta=2.0)

    print(
        f"\n[Ft-full-eval][Cluster {cluster_id:02d}] SUMMARY "
        f"(TRAIN, theta_ft={theta_use:.3f})\n"
        f"  F1_mean              = {F1_mean:.4f}\n"
        f"  IoU_mean             = {IoU_mean:.4f}\n"
        f"  F2_mean (per-fire)   = {F2_mean:.4f}\n"
        f"  F2_cluster (TP/FP/FN)= {F2_cluster:.4f}\n"
        f"  Tversky_mean         = {Tv_mean:.4f}"
    )

    cluster_summary = {
        "cluster_id": int(cluster_id),
        "n_train_fire": int(n_tr),
        "F1_mean": F1_mean,
        "IoU_mean": IoU_mean,
        "F2_mean_per_fire": F2_mean,
        "F2_cluster": F2_cluster,
        "Tversky_mean": Tv_mean,
        "theta_ft": float(theta_use),
        "theta_source": "optuna" if use_optuna else "fixed",
        "best_F2_cluster_optuna": float(best_F2_cluster),
    }

    sum_csv = ft_eval_dir / "ft_map_train_cluster_summary.csv"
    pd.DataFrame([cluster_summary]).to_csv(sum_csv, index=False)
    print(
        f"[Ft-full-eval][Cluster {cluster_id:02d}] "
        f"Saved cluster summary -> {sum_csv}"
    )

    return cluster_summary
