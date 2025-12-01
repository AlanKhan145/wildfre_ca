# data_io.py
"""
Module cung cấp:
- Thông tin phân cụm / split event từ JSON_PATH + event_split_csv.
- Danh sách TRAIN_CLUSTERS, TEST_CLUSTERS.
- Bảng DF_EVENT_SPLIT, ánh xạ EVENT2CLUSTER.
- (Legacy/optional) PATCH_DF_ALL, PATCH_DF_TRAIN, PATCH_DF_TEST nếu có file PATCH_INDEX_TRAIN.
- (Legacy/optional) INV_DF, AGG_FIRE nếu có file INVENTORY_PATH.

Thiết kế mới:
- KHÔNG còn phụ thuộc bắt buộc vào patch_index_train.csv và scene_inventory.csv.
- Nếu thiếu các file này, các DataFrame tương ứng sẽ là rỗng và code vẫn chạy bình thường.
"""

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from config import (
    JSON_PATH,
    PATCH_INDEX_TRAIN,
    INVENTORY_PATH,
    RANDOM_STATE,
)

# ========================== 1. JSON & EVENT SPLIT ==========================

if not JSON_PATH.is_file():
    raise FileNotFoundError(f"Không thấy JSON_PATH: {JSON_PATH}")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    DATA_JSON = json.load(f)

if "cluster_train_test_split" not in DATA_JSON:
    raise KeyError(
        "JSON_PATH không có key 'cluster_train_test_split'. "
        "Hãy chắc chắn đã chạy bước Data Understanding + Clustering."
    )

cluster_split = DATA_JSON["cluster_train_test_split"]

# ---- event_split_csv ----
event_split_csv = Path(cluster_split["event_split_csv"]).expanduser().resolve()
if not event_split_csv.is_file():
    raise FileNotFoundError(f"Không thấy event_split_csv: {event_split_csv}")

DF_EVENT_SPLIT = pd.read_csv(event_split_csv)

# Đảm bảo có (year, fire_id)
if ("year" not in DF_EVENT_SPLIT.columns) or ("fire_id" not in DF_EVENT_SPLIT.columns):
    if "event_key" in DF_EVENT_SPLIT.columns:
        tmp = DF_EVENT_SPLIT["event_key"].astype(str).str.split("/", n=1, expand=True)
        DF_EVENT_SPLIT["year"] = tmp[0].astype(int)
        DF_EVENT_SPLIT["fire_id"] = tmp[1]
    else:
        raise ValueError(
            "event_split_csv không có 'year','fire_id' cũng không có 'event_key'. "
            "Cần ít nhất một trong hai để tách event."
        )

if "cluster_id" not in DF_EVENT_SPLIT.columns:
    raise ValueError(
        "event_split_csv không có cột 'cluster_id'. "
        "Hãy đảm bảo file split có cột này."
    )

if "split" not in DF_EVENT_SPLIT.columns:
    raise ValueError(
        "event_split_csv không có cột 'split' (train/val/test). "
        "Hãy đảm bảo file split có cột này."
    )

DF_EVENT_SPLIT["year"] = DF_EVENT_SPLIT["year"].astype(int)
DF_EVENT_SPLIT["fire_id"] = DF_EVENT_SPLIT["fire_id"].astype(str)
DF_EVENT_SPLIT["cluster_id"] = DF_EVENT_SPLIT["cluster_id"].astype(int)
DF_EVENT_SPLIT["split"] = DF_EVENT_SPLIT["split"].astype(str)

print("Số event trong event_split:", len(DF_EVENT_SPLIT))
print(DF_EVENT_SPLIT.head())

# ======================== 2. TRAIN_CLUSTERS / TEST_CLUSTERS =================

# Ưu tiên dùng list có sẵn trong JSON (nếu có),
# nếu không thì tự suy ra từ DF_EVENT_SPLIT.
if "train_clusters" in cluster_split and "test_clusters" in cluster_split:
    TRAIN_CLUSTERS = sorted(int(c) for c in cluster_split["train_clusters"])
    TEST_CLUSTERS = sorted(int(c) for c in cluster_split["test_clusters"])
else:
    TRAIN_CLUSTERS = sorted(
        int(c)
        for c in DF_EVENT_SPLIT.loc[DF_EVENT_SPLIT["split"] == "train", "cluster_id"].unique()
    )
    TEST_CLUSTERS = sorted(
        int(c)
        for c in DF_EVENT_SPLIT.loc[DF_EVENT_SPLIT["split"] == "test", "cluster_id"].unique()
    )

print("Train clusters:", TRAIN_CLUSTERS)
print("Test  clusters:", TEST_CLUSTERS)

# =================== 3. (OPTIONAL) PATCH INDEX + GÁN CLUSTER =================

PATCH_DF_ALL = pd.DataFrame()
PATCH_DF_TRAIN = pd.DataFrame()
PATCH_DF_TEST = pd.DataFrame()

if PATCH_INDEX_TRAIN is not None and Path(PATCH_INDEX_TRAIN).is_file():
    PATCH_INDEX_TRAIN = Path(PATCH_INDEX_TRAIN).expanduser().resolve()
    print(f"[data_io] Đang load patch_index_train từ: {PATCH_INDEX_TRAIN}")

    PATCH_DF_ALL = pd.read_csv(PATCH_INDEX_TRAIN)
    print("patch_index (raw) shape:", PATCH_DF_ALL.shape)
    print(PATCH_DF_ALL.head())

    # Merge thêm cluster_id từ DF_EVENT_SPLIT
    PATCH_DF_ALL = PATCH_DF_ALL.merge(
        DF_EVENT_SPLIT[["year", "fire_id", "cluster_id"]],
        on=["year", "fire_id"],
        how="inner",
    )
    print("PATCH_DF_ALL sau merge cluster_id:", PATCH_DF_ALL.shape)
    print(PATCH_DF_ALL[["year", "fire_id", "cluster_id", "burned"]].head())

    PATCH_DF_TRAIN = (
        PATCH_DF_ALL[PATCH_DF_ALL["cluster_id"].isin(TRAIN_CLUSTERS)]
        .reset_index(drop=True)
    )
    print("PATCH_DF_TRAIN shape:", PATCH_DF_TRAIN.shape)
    if len(PATCH_DF_TRAIN) > 0:
        print("  pos_rate_train =", PATCH_DF_TRAIN["burned"].mean())

    PATCH_DF_TEST = (
        PATCH_DF_ALL[PATCH_DF_ALL["cluster_id"].isin(TEST_CLUSTERS)]
        .reset_index(drop=True)
    )
    print("PATCH_DF_TEST shape:", PATCH_DF_TEST.shape)
    if len(PATCH_DF_TEST) > 0:
        print("  pos_rate_test  =", PATCH_DF_TEST["burned"].mean())
else:
    print(
        f"[data_io][WARN] Không tìm thấy PATCH_INDEX_TRAIN ({PATCH_INDEX_TRAIN}). "
        "PATCH_DF_ALL/PATCH_DF_TRAIN/PATCH_DF_TEST sẽ là DataFrame rỗng."
    )

# ===================== 4. (OPTIONAL) scene_inventory + AGG ===================

INV_DF = pd.DataFrame()
AGG_FIRE = pd.DataFrame()

if INVENTORY_PATH is not None and Path(INVENTORY_PATH).is_file():
    INVENTORY_PATH = Path(INVENTORY_PATH).expanduser().resolve()
    print(f"[data_io] Đang load scene_inventory từ: {INVENTORY_PATH}")

    INV_DF = pd.read_csv(INVENTORY_PATH)
    print("scene_inventory shape:", INV_DF.shape)
    print(INV_DF.head())

    required_cols = [
        "split",
        "year",
        "fire_id",
        "date",
        "path",
        "n1_sampled",
        "n0_sampled",
        "n_cells_sampled",
    ]
    for col in required_cols:
        if col not in INV_DF.columns:
            raise ValueError(
                f"Thiếu cột '{col}' trong scene_inventory.csv. "
                f"Các cột hiện có: {list(INV_DF.columns)}"
            )

    needed_es_cols = {"year", "fire_id", "cluster_id"}
    missing_es = needed_es_cols - set(DF_EVENT_SPLIT.columns)
    if missing_es:
        raise ValueError(f"DF_EVENT_SPLIT thiếu các cột: {missing_es}")

    INV_DF["year"] = INV_DF["year"].astype(int)
    DF_EVENT_SPLIT["year"] = DF_EVENT_SPLIT["year"].astype(int)

    INV_DF["fire_id"] = INV_DF["fire_id"].astype(str)
    DF_EVENT_SPLIT["fire_id"] = DF_EVENT_SPLIT["fire_id"].astype(str)

    INV_DF = INV_DF.merge(
        DF_EVENT_SPLIT[["year", "fire_id", "cluster_id"]],
        on=["year", "fire_id"],
        how="left",
        validate="m:1",
    )

    if "cluster_id_x" in INV_DF.columns or "cluster_id_y" in INV_DF.columns:
        print("[INV] Phát hiện cột cluster_id_x/cluster_id_y, sẽ hợp nhất lại.")

        if "cluster_id_x" in INV_DF.columns and "cluster_id_y" in INV_DF.columns:
            INV_DF["cluster_id"] = INV_DF["cluster_id_y"].fillna(INV_DF["cluster_id_x"])
            INV_DF.drop(columns=["cluster_id_x", "cluster_id_y"], inplace=True)
        elif "cluster_id_y" in INV_DF.columns:
            INV_DF.rename(columns={"cluster_id_y": "cluster_id"}, inplace=True)
        elif "cluster_id_x" in INV_DF.columns:
            INV_DF.rename(columns={"cluster_id_x": "cluster_id"}, inplace=True)

    if "cluster_id" not in INV_DF.columns:
        raise ValueError(
            "Không tìm được cột 'cluster_id' trong INV_DF sau khi merge.\n"
            f"Các cột hiện có: {list(INV_DF.columns)}"
        )

    INV_DF["cluster_id"] = INV_DF["cluster_id"].fillna(-1).astype(int)

    print("[INV] Sau merge, một vài dòng mẫu:")
    print(INV_DF[["year", "fire_id", "split", "cluster_id"]].head())

    # ----- Thống kê theo fire (event) -----
    AGG_FIRE = (
        INV_DF.groupby(["cluster_id", "split", "year", "fire_id"], as_index=False)[
            ["n1_sampled", "n0_sampled", "n_cells_sampled"]
        ]
        .sum()
    )
    AGG_FIRE.rename(columns={"n1_sampled": "burned_sampled"}, inplace=True)

    print("\n===== TOP 10 vụ cháy (theo burned_sampled trong sample) =====")
    print(
        AGG_FIRE.sort_values("burned_sampled", ascending=False)
        .head(10)
    )
else:
    print(
        f"[data_io][WARN] Không tìm thấy INVENTORY_PATH ({INVENTORY_PATH}). "
        "INV_DF và AGG_FIRE sẽ là DataFrame rỗng."
    )

# ============================ 5. EVENT2CLUSTER ==============================

EVENT2CLUSTER: Dict[Tuple[int, str], int] = {
    (int(r["year"]), str(r["fire_id"])): int(r["cluster_id"])
    for _, r in DF_EVENT_SPLIT.iterrows()
}
print(f"[EVENT2CLUSTER] Có {len(EVENT2CLUSTER)} event được gán cụm.")
