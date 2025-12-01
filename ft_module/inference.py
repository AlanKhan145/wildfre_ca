# ft_module/inference.py
"""
Load Ft-Transformer models từ summary CSV.

- KHÔNG còn phụ thuộc TRAIN_CLUSTERS từ data_io.
- Nếu không truyền danh sách cụm, sẽ tự suy ra cluster_id từ FT_SUMMARY_CSV.
"""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch

from config import DEVICE, FT_SUMMARY_CSV
from .model import build_ft_model_for_inference, PatchTransformer


def load_ft_model_map(
    summary_csv: Path = FT_SUMMARY_CSV,
    device: torch.device = DEVICE,
    clusters: Optional[List[int]] = None,
    verbose: bool = True,
) -> Dict[int, PatchTransformer]:
    """
    STEP 2: Đọc FT_SUMMARY_CSV, load checkpoint Ft cho từng cluster.

    Trả về:
        ft_model_map: dict {cluster_id: PatchTransformer(model đã .eval().to(device))}

    Ghi chú:
    - Nếu clusters=None:
        + Sẽ tự suy ra danh sách cluster_id từ cột 'cluster_id' trong summary_csv.
    - best_thr_ft (nếu có) vẫn nằm trong FT_SUMMARY_CSV,
      stage CA / evaluation có thể đọc để dùng threshold hợp lý.
    """
    ft_model_map: Dict[int, PatchTransformer] = {}

    summary_csv = Path(summary_csv).expanduser()
    if not summary_csv.is_file():
        if verbose:
            print(f"[STEP 2][WARN] Không tìm thấy summary Ft: {summary_csv}")
        return ft_model_map

    try:
        df = pd.read_csv(summary_csv)
    except Exception as e:
        if verbose:
            print(f"[STEP 2][WARN] Lỗi đọc summary Ft ({summary_csv}): {e}")
        return ft_model_map

    required_cols = {"cluster_id", "ckpt_path"}
    if not required_cols.issubset(df.columns):
        if verbose:
            missing = required_cols - set(df.columns)
            print(f"[STEP 2][WARN] Summary Ft thiếu cột {missing}, không load được Ft.")
        return ft_model_map

    if clusters is None:
        if "cluster_id" not in df.columns:
            if verbose:
                print(
                    "[STEP 2][WARN] clusters=None nhưng summary không có 'cluster_id'."
                )
            return ft_model_map
        clusters = sorted(int(c) for c in df["cluster_id"].unique())
        if verbose:
            print(
                f"[STEP 2] clusters=None -> suy ra từ summary_csv: {clusters}"
            )

    clusters_set = set(int(c) for c in clusters)

    for _, row in df.iterrows():
        cid = int(row["cluster_id"])

        if cid not in clusters_set:
            continue

        status = str(row.get("status", "")).lower()
        if status not in {"ok", "ok_skipped", "skipped", ""}:
            if verbose:
                print(f"[STEP 2] Cluster {cid}: status={status} -> bỏ qua.")
            continue

        ckpt_path = Path(str(row["ckpt_path"])).expanduser()
        if not ckpt_path.is_file():
            if verbose:
                print(
                    f"[STEP 2][WARN] Cluster {cid}: không tìm thấy checkpoint {ckpt_path}"
                )
            continue

        try:
            state_dict = torch.load(ckpt_path, map_location=device)
        except Exception as e:
            if verbose:
                print(
                    f"[STEP 2][WARN] Cluster {cid}: lỗi load checkpoint {ckpt_path}: {e}"
                )
            continue

        model = build_ft_model_for_inference()
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()

        ft_model_map[cid] = model
        if verbose:
            best_thr = row.get("best_thr_ft", float("nan"))
            print(
                f"[STEP 2] Đã load Ft model cho cluster {cid} từ {ckpt_path} "
                f"(best_thr_ft={best_thr})"
            )

    if verbose:
        print(f"[STEP 2] Tổng số cluster load Ft thành công: {len(ft_model_map)}")

    return ft_model_map
