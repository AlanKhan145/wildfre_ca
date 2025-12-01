# ft_module/train_all.py
"""
Huấn luyện Ft-Transformer (Ft-GNN) THEO CỤM, tự chuẩn bị patch từ dữ liệu gốc.

Nâng cấp:
- Dùng WeightedRandomSampler trong DataLoader train (xử lý dữ liệu cực lệch).
- Không cho band FIRE (BAND_FIRE) đi vào input Ft để tránh target leakage.
- Metric epoch-level được log với thr=0.5 (match với cách đánh giá Ft_map).
- Sau khi train xong 1 cụm, nếu có tập val:
    + Thu thập y_true, y_prob.
    + Dùng Optuna tối ưu threshold (0–1) để maximize F2-score (thiên về positive).
    + Lưu best_thr_ft & best_F2_ft vào summary Ft CSV.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryAUROC
import wandb
import optuna

from config import (
    DEVICE,
    PATCH_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    FT_ROOT,          # thư mục gốc cho Ft (outputs/.../ft)
    FT_SUMMARY_CSV,   # file summary Ft theo cụm
    WANDB_PROJECT,
    EXPERIMENT_NAME,
    RANDOM_STATE,
    N_BANDS,
    BAND_FIRE,
)

from .dataset import (
    build_dataloaders_for_cluster,
    build_patch_index_for_cluster,
    discover_clusters_for_split,
)
from .model import PatchTransformer, BCEDiceLoss, make_ft_model_and_loss


# ========================================================================
#  0. CẤU HÌNH FEATURE DÙNG CHO Ft (LOẠI BỎ BAND_FIRE)
# ========================================================================

# Các kênh dùng cho Ft: bỏ band FIRE để tránh mô hình "nhìn thấy" nhãn trực tiếp
FT_FEATURE_INDICES: List[int] = [i for i in range(N_BANDS) if i != BAND_FIRE]
print(
    f"[Ft] Using {len(FT_FEATURE_INDICES)}/{N_BANDS} bands for input "
    f"(exclude BAND_FIRE={BAND_FIRE})"
)


# ========================================================================
#  1. HÀM CHẠY 1 EPOCH (TRAIN / VAL)
# ========================================================================


def run_epoch_ft(
    model: PatchTransformer,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    metric_auc: BinaryAUROC,
    loader: DataLoader,
    train: bool = True,
    phase: str = "TR",
    max_grad_norm: float = 5.0,
    thr: float = 0.5,
):
    """
    Chạy 1 epoch cho Ft-Transformer (Ft-GNN).

    Trả về:
        loss, AUC, F1, Precision, Recall, ACC

    Lưu ý:
    - thr ở đây chỉ dùng để tính metric F1/P/R cho logging theo epoch.
    - Threshold tối ưu thật sự sẽ được tìm bằng Optuna sau khi train xong (nếu có val).
    - Ở đây dùng mặc định thr=0.5 để metric epoch-level "thật" hơn
      so với việc threshold Ft_map tại 0.5.
    """
    if loader is None:
        print(f"[Ft][{phase}] loader=None -> bỏ qua.")
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    model.train(train)
    metric_auc.reset()

    total_loss = 0.0
    n_samples = 0

    tp = fp = tn = fn = 0
    eps = 1e-8

    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=PIN_MEMORY)
        yb = yb.to(DEVICE, non_blocking=PIN_MEMORY).float()

        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = criterion(logits, yb)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()

        bs = xb.size(0)
        total_loss += loss.item() * bs
        n_samples += bs

        with torch.no_grad():
            probs = torch.sigmoid(logits.detach())
            preds = (probs >= thr).long()
            y_true = yb.long()

            metric_auc.update(probs, y_true)

            tp += ((preds == 1) & (y_true == 1)).sum().item()
            fp += ((preds == 1) & (y_true == 0)).sum().item()
            tn += ((preds == 0) & (y_true == 0)).sum().item()
            fn += ((preds == 0) & (y_true == 1)).sum().item()

    if n_samples == 0:
        print(f"[Ft][{phase}] Không có sample nào trong loader.")
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    mean_loss = total_loss / n_samples
    auc_val = float(metric_auc.compute().item())

    prec_val = tp / (tp + fp + eps)
    rec_val = tp / (tp + fn + eps)
    f1_val = 2 * prec_val * rec_val / (prec_val + rec_val + eps)
    acc_val = (tp + tn) / (tp + tn + fp + fn + eps)

    print(
        f"[Ft][{phase}] thr={thr:.2f} | "
        f"loss={mean_loss:.4f}, AUC={auc_val:.3f}, F1={f1_val:.3f}, "
        f"P={prec_val:.3f}, R={rec_val:.3f}, ACC={acc_val:.3f}"
    )
    return mean_loss, auc_val, f1_val, prec_val, rec_val, acc_val


# ========================================================================
#  1b. THU THẬP PROBS & TARGETS + OPTUNA TỐI ƯU THRESHOLD
# ========================================================================

@torch.no_grad()
def _collect_probs_and_targets(
    model: PatchTransformer,
    loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Chạy inference trên loader, trả về:
        y_true: [N]
        y_prob: [N] (sigmoid logits)
    """
    y_true_list: List[np.ndarray] = []
    y_prob_list: List[np.ndarray] = []

    model.eval()
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=PIN_MEMORY)
        yb = yb.to(DEVICE).float()

        logits = model(xb)
        probs = torch.sigmoid(logits)

        y_true_list.append(yb.cpu().numpy().astype(np.float32))
        y_prob_list.append(probs.cpu().numpy().astype(np.float32))

    if not y_true_list:
        return np.array([]), np.array([])

    y_true = np.concatenate(y_true_list, axis=0)
    y_prob = np.concatenate(y_prob_list, axis=0)
    return y_true, y_prob


def _f_beta_score(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr: float,
    beta: float = 2.0,
    eps: float = 1e-8,
) -> float:
    """
    Tính F_beta cho positive class với threshold cho trước.
    """
    y_pred = (y_prob >= thr).astype(np.uint8)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)

    beta2 = beta * beta
    denom = beta2 * prec + rec
    if denom <= eps:
        return 0.0
    return float((1.0 + beta2) * prec * rec / denom)


def _optimize_ft_threshold_optuna(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 2.0,
    n_trials: int = 40,
) -> Tuple[float, float]:
    """
    Dùng Optuna để tìm threshold tối ưu (maximize F_beta) cho Ft trên tập val.
    """
    if y_true.size == 0:
        return 0.5, 0.0

    def objective(trial: optuna.Trial) -> float:
        thr = trial.suggest_float("thr", 0.05, 0.95)
        score = _f_beta_score(y_true, y_prob, thr, beta=beta)
        trial.set_user_attr("F_beta", score)
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_thr = float(study.best_params["thr"])
    best_score = float(study.best_value)
    print(
        f"[Ft][Threshold-Optuna] best_thr={best_thr:.3f}, "
        f"best_F{beta:.0f}={best_score:.4f}"
    )
    return best_thr, best_score


# ========================================================================
#  2. TRAIN Ft-Transformer CHO 1 CỤM
# ========================================================================


def train_ft_for_one_cluster(
    cluster_id: int,
    exp_root: Path,
    n_epochs: int = 40,
    patience: int = 5,
    use_wandb: bool = True,
    wandb_project: str = WANDB_PROJECT,
    exp_name: str = EXPERIMENT_NAME,
    snapshot_col: str = "path",
):
    """
    Train Ft-Transformer (Ft-GNN) cho 1 cụm.

    Steps:
    - build_patch_index_for_cluster -> patch_df_all & inv_df.
    - build_dataloaders_for_cluster -> df_tr, df_val, dl_tr, dl_val.
      * Quan trọng: truyền feature_indices=FT_FEATURE_INDICES để bỏ BAND_FIRE.
    - Train nhiều epoch với early stopping theo val_F1 (default thr_meta=0.5).
    - Nếu có val_loader: chạy Optuna tìm best threshold theo F2 trên toàn val.
    """
    patch_df_all, inv_df = build_patch_index_for_cluster(
        cluster_id=cluster_id,
        split="train",
    )

    if snapshot_col not in inv_df.columns:
        raise ValueError(
            f"inventory_df không có cột '{snapshot_col}'. "
            f"Các cột hiện có: {list(inv_df.columns)}"
        )

    df_tr, df_val, dl_tr, dl_val = build_dataloaders_for_cluster(
        cluster_id=cluster_id,
        patch_df_all=patch_df_all,
        inv_df=inv_df,
        patch_size=PATCH_SIZE,
        snapshot_col=snapshot_col,
        feature_indices=FT_FEATURE_INDICES,  # <-- loại bỏ BAND_FIRE khỏi input
    )
    pos_rate = float(df_tr["burned"].mean())

    model, optimizer, criterion, metric_auc = make_ft_model_and_loss(pos_rate)

    exp_dir = exp_root / f"cluster_{cluster_id:02d}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = exp_dir / f"{exp_name}_cluster{cluster_id:02d}_ft.pt"
    csv_path = exp_dir / f"{exp_name}_cluster{cluster_id:02d}_ft_log.csv"

    meta_log_path = exp_dir / "meta.txt"
    with meta_log_path.open("w", encoding="utf-8") as f:
        f.write(f"Cluster ID: {cluster_id}\n")
        f.write(f"Num train patches: {len(df_tr)}\n")
        f.write(f"Num val   patches: {len(df_val)}\n")
        f.write(f"Train pos_rate: {pos_rate:.10f}\n")
        f.write(f"Snapshot column: {snapshot_col}\n")
        f.write(f"Feature indices (Ft): {FT_FEATURE_INDICES}\n")

    run = None
    if use_wandb and os.environ.get("WANDB_MODE", "disabled") != "disabled":
        run = wandb.init(
            project=wandb_project,
            name=f"{exp_name}_cluster{cluster_id:02d}_Ft",
            config={
                "cluster_id": cluster_id,
                "patch_size": PATCH_SIZE,
                "pos_rate": pos_rate,
                "n_epochs": n_epochs,
                "model": "Ft-GridGNN",
                "batch_size": BATCH_SIZE,
                "snapshot_col": snapshot_col,
                "feature_indices": FT_FEATURE_INDICES,
                "stage": "Ft-Transformer",
            },
            reinit=True,
        )

    best_score = -math.inf
    best_state = None
    best_epoch = 0
    best_val_auc = float("nan")
    patience_left = patience

    history: List[Dict[str, Any]] = []

    last_tr_auc = last_tr_f1 = last_tr_acc = float("nan")
    last_val_auc = last_val_f1 = last_val_acc = float("nan")

    # Threshold tạm dùng trong epoch-level logging (match với theta_ft=0.5)
    epoch_thr = 0.5

    for ep in range(1, n_epochs + 1):
        tr_loss, tr_auc, tr_f1, tr_p, tr_r, tr_acc = run_epoch_ft(
            model, optimizer, criterion, metric_auc, dl_tr,
            train=True, phase="TR", thr=epoch_thr
        )

        last_tr_auc = tr_auc
        last_tr_f1 = tr_f1
        last_tr_acc = tr_acc

        if dl_val is not None:
            val_loss, val_auc, val_f1, val_p, val_r, val_acc = run_epoch_ft(
                model, optimizer, criterion, metric_auc, dl_val,
                train=False, phase="VAL", thr=epoch_thr
            )
        else:
            val_loss, val_auc, val_f1, val_p, val_r, val_acc = (
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
            )

        last_val_auc = val_auc
        last_val_f1 = val_f1
        last_val_acc = val_acc

        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss,
                "train_auc": tr_auc,
                "train_f1": tr_f1,
                "train_precision": tr_p,
                "train_recall": tr_r,
                "train_acc": tr_acc,
                "val_loss": val_loss,
                "val_auc": val_auc,
                "val_f1": val_f1,
                "val_precision": val_p,
                "val_recall": val_r,
                "val_acc": val_acc,
            }
        )

        if use_wandb and run is not None:
            run.log(
                {
                    "epoch": ep,
                    "train_loss": tr_loss,
                    "train_auc": tr_auc,
                    "train_f1": tr_f1,
                    "train_precision": tr_p,
                    "train_recall": tr_r,
                    "train_acc": tr_acc,
                    "val_loss": val_loss,
                    "val_auc": val_auc,
                    "val_f1": val_f1,
                    "val_precision": val_p,
                    "val_recall": val_r,
                    "val_acc": val_acc,
                }
            )

        # Early stopping dựa trên F1 (epoch_thr=0.5)
        score = val_f1 if not math.isnan(val_f1) else tr_f1
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = ep
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1

        print(
            f"[Cluster {cluster_id}][EP {ep:02d}] "
            f"TR AUC={tr_auc:.3f}, TR F1={tr_f1:.3f} | "
            f"VAL AUC={val_auc:.3f}, VAL F1={val_f1:.3f}, "
            f"best_F1={best_score:.3f}, patience_left={patience_left}"
        )

        if patience_left <= 0:
            print(f"[Cluster {cluster_id}] Early stopping tại epoch {ep}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, ckpt_path)
        print(f"[Cluster {cluster_id}] Saved best Ft checkpoint -> {ckpt_path}")
    else:
        print(f"[Cluster {cluster_id}] Không có best_state, không lưu checkpoint.")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_auc",
                "train_f1",
                "train_precision",
                "train_recall",
                "train_acc",
                "val_loss",
                "val_auc",
                "val_f1",
                "val_precision",
                "val_recall",
                "val_acc",
            ],
        )
        writer.writeheader()
        writer.writerows(history)
    print(f"[Cluster {cluster_id}] Saved Ft log CSV -> {csv_path}")

    # ----------------- OPTUNA TỐI ƯU THRESHOLD (Ft) -----------------
    best_thr_ft = float("nan")
    best_F2_ft = float("nan")
    if (dl_val is not None) and (len(df_val) > 0):
        y_true, y_prob = _collect_probs_and_targets(model, dl_val)
        if y_true.size > 0:
            best_thr_ft, best_F2_ft = _optimize_ft_threshold_optuna(
                y_true, y_prob, beta=2.0, n_trials=40
            )

    if use_wandb and run is not None:
        df_hist = pd.DataFrame(history)
        tbl = wandb.Table(dataframe=df_hist)
        run.log({"Ft_training_history": tbl})
        run.summary["best_epoch"] = best_epoch
        run.summary["best_f1"] = best_score if best_score > -1e-8 else float("nan")
        run.summary["best_val_auc"] = best_val_auc
        run.summary["best_thr_ft"] = best_thr_ft
        run.summary["best_F2_ft"] = best_F2_ft
        run.finish()

    summary = {
        "cluster_id": int(cluster_id),
        "n_train": int(len(df_tr)),
        "n_val": int(len(df_val)),
        "pos_rate": float(pos_rate),
        "best_epoch": int(best_epoch),
        "best_f1": float(best_score if best_score > -1e-8 else float("nan")),
        "best_val_auc": float(best_val_auc),
        "last_tr_auc": float(last_tr_auc),
        "last_tr_f1": float(last_tr_f1),
        "last_tr_acc": float(last_tr_acc),
        "last_val_auc": float(last_val_auc),
        "last_val_f1": float(last_val_f1),
        "last_val_acc": float(last_val_acc),
        "best_thr_ft": float(best_thr_ft),
        "best_F2_ft": float(best_F2_ft),
        "ckpt_path": str(ckpt_path),
        "csv_path": str(csv_path),
    }

    return ckpt_path, csv_path, summary


# ========================================================================
#  3. LƯU SUMMARY
# ========================================================================


def save_cluster_summary_map(
    summary_map: Dict[int, Dict[str, Any]],
    path: Path,
) -> None:
    if not summary_map:
        return
    df = pd.DataFrame(list(summary_map.values()))
    if "cluster_id" in df.columns:
        df["cluster_id"] = df["cluster_id"].astype(int)
        df = df.sort_values("cluster_id")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[SUMMARY] Đã ghi {len(df)} dòng summary -> {path}")


# ========================================================================
#  4. TRAIN FT-TRANSFORMER CHO TẤT CẢ CỤM (SPLIT = TRAIN)
# ========================================================================


def train_all_ft_clusters():
    """
    STEP 1: train Ft-Transformer theo cụm + resume/skip.

    - Tự đọc event_split_csv -> tìm danh sách TRAIN CLUSTERS.
    - Mỗi cụm train xong sẽ có:
        best_epoch, best_f1, best_val_auc, best_thr_ft (Optuna F2 trên val).
    """
    FT_ROOT.mkdir(parents=True, exist_ok=True)

    SNAPSHOT_COL = "path"
    SUMMARY_PATH = FT_SUMMARY_CSV

    existing_summary_map: Dict[int, Dict[str, Any]] = {}
    if SUMMARY_PATH.is_file():
        try:
            old_df = pd.read_csv(SUMMARY_PATH)
            if "cluster_id" in old_df.columns:
                for _, row in old_df.iterrows():
                    cid_int = int(row["cluster_id"])
                    existing_summary_map[cid_int] = row.to_dict()
            print(
                f"[RESUME] Đã đọc summary cũ từ {SUMMARY_PATH} "
                f"(có {len(existing_summary_map)} cụm)."
            )
        except Exception as e:
            print(
                f"[RESUME] Không đọc được summary cũ ({SUMMARY_PATH}), bỏ qua. "
                f"Err = {e}"
            )

    final_summary_map: Dict[int, Dict[str, Any]] = dict(existing_summary_map)
    all_ckpts: List[str] = []
    all_logs: List[str] = []

    print("\n===== STEP 1: TRAIN Ft-TRANSFORMER THEO CỤM =====")

    train_clusters = discover_clusters_for_split(split="train")
    if not train_clusters:
        print("[MAIN] Không có cụm nào để train (train_clusters trống).")
        return final_summary_map

    n_trained = 0
    n_skipped = 0
    n_failed = 0

    for cid in sorted(train_clusters):
        print("\n" + "=" * 80)
        print(f"[MAIN] Xử lý Ft-Transformer cho cluster {cid}")
        print("=" * 80)

        if cid in existing_summary_map:
            s = existing_summary_map[cid]
            ckpt_path = Path(str(s.get("ckpt_path", ""))).expanduser()
            csv_path = Path(str(s.get("csv_path", ""))).expanduser()

            if ckpt_path.is_file() and csv_path.is_file():
                orig_status = str(s.get("status", "")).lower()
                if orig_status == "ok":
                    new_status = "ok_skipped"
                else:
                    new_status = "skipped"

                print(
                    f"[SKIP] Cluster {cid}: đã train xong trước đó (status={orig_status}).\n"
                    f"  - ckpt: {ckpt_path}\n"
                    f"  - log : {csv_path}"
                )

                s["status"] = new_status
                final_summary_map[cid] = s

                all_ckpts.append(str(ckpt_path))
                all_logs.append(str(csv_path))
                save_cluster_summary_map(final_summary_map, SUMMARY_PATH)

                n_skipped += 1
                continue
            else:
                print(
                    f"[RESUME] Cluster {cid}: summary cũ có nhưng thiếu ckpt/log, "
                    "sẽ train lại cụm này..."
                )

        try:
            ckpt, log_csv, summary = train_ft_for_one_cluster(
                cluster_id=cid,
                exp_root=FT_ROOT,
                n_epochs=100,
                patience=5,
                use_wandb=True,
                wandb_project=WANDB_PROJECT,
                exp_name=EXPERIMENT_NAME,
                snapshot_col=SNAPSHOT_COL,
            )

            summary = dict(summary)
            summary["cluster_id"] = cid
            summary["ckpt_path"] = str(ckpt)
            summary["csv_path"] = str(log_csv)
            summary["status"] = "ok"

            all_ckpts.append(str(ckpt))
            all_logs.append(str(log_csv))
            final_summary_map[cid] = summary
            save_cluster_summary_map(final_summary_map, SUMMARY_PATH)

            n_trained += 1

        except Exception as e:
            print(f"[ERROR] Lỗi khi train cluster {cid}: {e}")
            err_summary = {
                "cluster_id": cid,
                "ckpt_path": "",
                "csv_path": "",
                "status": "failed",
                "error_msg": str(e),
            }
            final_summary_map[cid] = {
                **existing_summary_map.get(cid, {}),
                **err_summary,
            }
            save_cluster_summary_map(final_summary_map, SUMMARY_PATH)

            n_failed += 1
            continue

    print("\n===== STEP 1 DONE: Ft-TRANSFORMER THEO CỤM =====")
    print(f"  - Train mới / train lại : {n_trained}")
    print(f"  - Skip (đã có ckpt+log): {n_skipped}")
    print(f"  - Failed               : {n_failed}")
    print(f"  - Tổng cụm trong TRAIN_CLUSTERS (từ split=train): {len(train_clusters)}")

    print("\n=== TỔNG KẾT KẾT QUẢ TỪNG CỤM Ft (best theo F1 + threshold F2) ===")
    for cid in sorted(final_summary_map.keys()):
        s = final_summary_map[cid]

        status = str(s.get("status", "unknown"))
        pos_rate = s.get("pos_rate", np.nan)
        best_ep = s.get("best_epoch", np.nan)
        best_f1 = s.get("best_f1", np.nan)
        best_auc = s.get("best_val_auc", np.nan)
        best_thr_ft = s.get("best_thr_ft", np.nan)
        best_F2_ft = s.get("best_F2_ft", np.nan)
        n_tr = s.get("n_train", np.nan)
        n_val = s.get("n_val", np.nan)

        print(
            f"Cluster {cid:2d} | status={status:10s} | "
            f"train={int(n_tr) if pd.notna(n_tr) else -1:6d}, "
            f"val={int(n_val) if pd.notna(n_val) else -1:6d}, "
            f"pos_rate={float(pos_rate):.6f} | "
            f"best_ep={int(best_ep) if pd.notna(best_ep) else -1:02d}, "
            f"best_F1={float(best_f1):.3f}, "
            f"best_val_AUC={float(best_auc):.3f}, "
            f"best_thr_ft={float(best_thr_ft):.3f}, "
            f"best_F2_ft={float(best_F2_ft):.3f}"
        )

    return final_summary_map
