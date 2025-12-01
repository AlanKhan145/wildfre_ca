from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from config import (
    WS_ROOT,        # thư mục gốc WildfireSpreadTS
    JSON_PATH,      # outputs/.../data_understanding_wildfirets.json
    PATCH_SIZE,
    N_BANDS,
    RANDOM_STATE,
    BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    BAND_FIRE,      # chỉ số band (0-based) dùng làm mask cháy
)

from .normalization import normalize_raster_01

# ==================== CẤU HÌNH SAMPLING (MỚI: TẮT MẶC ĐỊNH) ====================

# Nếu muốn bật lại sampling neg/pos theo event, đặt NEG_PER_POS_PATCH > 0.
# MẶC ĐỊNH: None -> KHÔNG SAMPLING, DÙNG TẤT CẢ POS + NEG.
NEG_PER_POS_PATCH: Optional[float] = None

# Giới hạn tổng số patch (cho mỗi cụm). Nếu None -> không giới hạn.
MAX_PATCH_PER_CLUSTER: Optional[int] = None

# Hệ số boost thêm cho lớp cháy trong WeightedRandomSampler
POS_SAMPLER_BOOST: float = 2.0

rng = np.random.default_rng(RANDOM_STATE)


# ========================================================================
#  ĐỌC EVENT_SPLIT_CSV TỪ JSON
# ========================================================================

def load_event_split_table() -> pd.DataFrame:
    """
    Đọc bảng event_split (train/val/test + cluster_id) từ file JSON_PATH.

    JSON_PATH:
        outputs/data_visual/data_understanding_wildfirets.json
        -> key: ["cluster_train_test_split"]["event_split_csv"]
    """
    if not JSON_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy JSON_PATH: {JSON_PATH}")

    with JSON_PATH.open("r", encoding="utf-8") as f:
        du_json = json.load(f)

    if "cluster_train_test_split" not in du_json:
        raise KeyError(
            "JSON không có key 'cluster_train_test_split'. "
            "Hãy chắc chắn đã chạy bước Data Understanding + Clustering."
        )

    csplit = du_json["cluster_train_test_split"]
    event_split_csv = Path(csplit["event_split_csv"]).expanduser().resolve()
    if not event_split_csv.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy event_split_csv: {event_split_csv}"
        )

    df = pd.read_csv(event_split_csv)

    # Chuẩn hoá để chắc chắn có (year, fire_id)
    have_year_fire = {"year", "fire_id"}.issubset(df.columns)
    have_event_key = "event_key" in df.columns

    if not have_year_fire:
        if not have_event_key:
            raise ValueError(
                "event_split_csv phải có cặp (year, fire_id) hoặc có cột 'event_key' "
                "để suy ra. Hiện tại thiếu cả hai."
            )

        def _parse_event_key(ev: object) -> Tuple[int, str]:
            s = str(ev).strip()
            if "/" in s:
                ys, fid = s.split("/", 1)
                return int(ys), fid
            m = re.match(r"(\d{4})[._-](fire_\d+)", s)
            if m:
                return int(m.group(1)), m.group(2)
            raise ValueError(
                f"Không parse được event_key='{s}' thành (year, fire_id). "
                "Hãy đảm bảo event_key có dạng '2018/fire_21458798' "
                "hoặc '2018_fire_21458798'."
            )

        years_fire: List[Tuple[int, str]] = [
            _parse_event_key(v) for v in df["event_key"]
        ]
        df["year"] = [y for (y, _) in years_fire]
        df["fire_id"] = [fid for (_, fid) in years_fire]

    required_cols = {"year", "fire_id", "split", "cluster_id"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"event_split_csv thiếu các cột {missing}. "
            f"Các cột hiện có: {list(df.columns)}"
        )

    df["year"] = df["year"].astype(int)
    df["fire_id"] = df["fire_id"].astype(str)
    df["cluster_id"] = df["cluster_id"].astype(int)
    df["split"] = df["split"].astype(str)

    return df


def discover_clusters_for_split(split: str = "train") -> List[int]:
    """
    Trả về danh sách cluster_id có sự kiện thuộc split chỉ định (vd: 'train').
    """
    df = load_event_split_table()
    df_s = df.loc[df["split"] == split]
    if df_s.empty:
        print(f"[discover_clusters_for_split] Không thấy event nào với split='{split}'.")
        return []

    clusters = sorted(int(c) for c in df_s["cluster_id"].unique())
    print(
        f"[discover_clusters_for_split] split='{split}' có {len(clusters)} cụm: {clusters}"
    )
    return clusters


# ========================================================================
#  QUÉT TẤT CẢ SCENE .tif CỦA MỖI EVENT
# ========================================================================

def _list_event_tifs(
    year: int,
    fire_id: str,
    ws_root: Path = WS_ROOT,
) -> List[Path]:
    """
    Liệt kê tất cả file .tif của 1 event trong WS_ROOT/year/fire_id.
    """
    fire_dir = ws_root / f"{year}" / str(fire_id)
    if not fire_dir.is_dir():
        print(f"[WARN] Không tìm thấy thư mục event {year}/{fire_id}: {fire_dir}")
        return []

    tif_paths = sorted(fire_dir.glob("*.tif"))
    if not tif_paths:
        print(f"[WARN] Event {year}/{fire_id} không có file .tif nào.")
    return tif_paths


def _iter_scenes_for_events(
    events_df: pd.DataFrame,
    ws_root: Path = WS_ROOT,
) -> List[Dict[str, Any]]:
    """
    Tạo list scene dict cho tập event cho trước (year, fire_id).

    - Mỗi event DÙNG TẤT CẢ snapshot .tif trong thư mục year/fire_id.
    - Không còn chọn 1 ngày "đỉnh cháy" hay BBOX nữa.

    Mỗi phần tử:
        {
            "year": int,
            "fire_id": str,
            "date": str (vd '2018-07-03'),
            "path": Path
        }
    """
    scenes: List[Dict[str, Any]] = []

    for _, row in events_df.iterrows():
        year = int(row["year"])
        fire_id = str(row["fire_id"])

        tif_paths = _list_event_tifs(year, fire_id, ws_root=ws_root)
        for p in tif_paths:
            scenes.append(
                {
                    "year": year,
                    "fire_id": fire_id,
                    "date": p.stem,
                    "path": p,
                }
            )

    print(
        f"[_iter_scenes_for_events] Tổng {len(scenes)} snapshot "
        f"cho {len(events_df)} event."
    )
    return scenes


# ========================================================================
#  XÂY PATCH INDEX CHO 1 CỤM – FULL IMAGE (KHÔNG ZOOM BBOX, KHÔNG SAMPLING)
# ========================================================================

def build_patch_index_for_cluster(
    cluster_id: int,
    split: str = "train",
    ws_root: Path = WS_ROOT,
    patch_size: int = PATCH_SIZE,
    neg_per_pos: Optional[float] = NEG_PER_POS_PATCH,  # hiện tại mặc định = None -> không dùng
    max_patches: Optional[int] = MAX_PATCH_PER_CLUSTER,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Xây patch index + inventory cho 1 cụm (cluster_id) từ dữ liệu gốc WildfireSpreadTS.

    CHẾ ĐỘ MỚI – FULL IMAGE, KHÔNG SAMPLING POS/NEG:
    - Dùng event_split_csv để lọc các (year, fire_id) có:
        + split == 'train' / 'val' / 'test'
        + cluster_id == cluster_id cần chuẩn bị
    - Mỗi event:
        + DÙNG TẤT CẢ snapshot .tif trong thư mục year/fire_id.
        + Cho phép TẤT CẢ tâm patch nằm trên toàn ảnh.
          Thiếu biên được xử lý bằng padding trong _extract_patch.
    - Pos: TẤT CẢ pixel cháy trên toàn ảnh.
    - Neg: TẤT CẢ pixel không cháy trên toàn ảnh.
    - Event không có pos: vẫn giữ toàn bộ pixel neg (rất quan trọng để
      phân phối train ~ phân phối khi suy luận Ft_map full-image).

    Trả về:
        patch_df: một dòng ~ 1 tâm patch
        inv_df  : inventory các snapshot sử dụng
    """
    print(
        f"[build_patch_index_for_cluster] Bắt đầu cho cluster={cluster_id}, "
        f"split='{split}' (FULL IMAGE, NO SAMPLING)"
    )

    df_split = load_event_split_table()
    df_events = df_split.loc[
        (df_split["split"] == split) & (df_split["cluster_id"] == cluster_id)
    ].copy()

    if df_events.empty:
        raise RuntimeError(
            f"[Cluster {cluster_id}] Không có event nào với split='{split}'."
        )

    # Dùng TẤT CẢ snapshot (.tif) của mọi event thuộc cụm + split
    scenes = _iter_scenes_for_events(df_events, ws_root=ws_root)
    if not scenes:
        raise RuntimeError(
            f"[Cluster {cluster_id}] Không tìm thấy snapshot nào trong WS_ROOT."
        )

    pos_list: List[pd.DataFrame] = []
    neg_list: List[pd.DataFrame] = []

    # --------- QUÉT TẤT CẢ SNAPSHOT, GOM POS / NEG TRÊN TOÀN ẢNH ----------
    for scene in scenes:
        path: Path = scene["path"]
        year = scene["year"]
        fire_id = scene["fire_id"]
        date_str = scene["date"]

        try:
            with rasterio.open(path) as src:
                fire_arr = src.read(BAND_FIRE + 1).astype(np.float32)
                height, width = fire_arr.shape
        except Exception as e:
            print(f"[WARN] Lỗi đọc {path}: {e}")
            continue

        if height <= 1 or width <= 1:
            print(
                f"[WARN] Snapshot quá nhỏ: {path}, "
                f"shape=({height}, {width}) -> bỏ qua."
            )
            continue

        # Tâm patch hợp lệ: FULL IMAGE (mọi pixel đều có thể làm tâm).
        valid_mask = np.ones_like(fire_arr, dtype=bool)

        # Binarize cháy / không cháy
        fire_bin = np.where(
            np.isfinite(fire_arr) & (fire_arr > 0),
            1,
            0,
        ).astype(np.uint8)

        pos_idx = np.flatnonzero((fire_bin == 1) & valid_mask)
        neg_idx = np.flatnonzero((fire_bin == 0) & valid_mask)

        if pos_idx.size:
            r_pos, c_pos = np.unravel_index(pos_idx, fire_bin.shape)
            pos_list.append(
                pd.DataFrame(
                    {
                        "cluster_id": np.full_like(r_pos, cluster_id, dtype=np.int32),
                        "year": np.full_like(r_pos, year, dtype=np.int16),
                        "fire_id": np.full_like(r_pos, fire_id, dtype=object),
                        "date": np.full_like(r_pos, date_str, dtype=object),
                        "path": np.full_like(r_pos, str(path), dtype=object),
                        "height": np.full_like(r_pos, height, dtype=np.int32),
                        "width": np.full_like(r_pos, width, dtype=np.int32),
                        "row": r_pos.astype(np.int32),
                        "col": c_pos.astype(np.int32),
                        "burned": np.ones_like(r_pos, dtype=np.uint8),
                    }
                )
            )

        if neg_idx.size:
            r_neg, c_neg = np.unravel_index(neg_idx, fire_bin.shape)
            neg_list.append(
                pd.DataFrame(
                    {
                        "cluster_id": np.full_like(r_neg, cluster_id, dtype=np.int32),
                        "year": np.full_like(r_neg, year, dtype=np.int16),
                        "fire_id": np.full_like(r_neg, fire_id, dtype=object),
                        "date": np.full_like(r_neg, date_str, dtype=object),
                        "path": np.full_like(r_neg, str(path), dtype=object),
                        "height": np.full_like(r_neg, height, dtype=np.int32),
                        "width": np.full_like(r_neg, width, dtype=np.int32),
                        "row": r_neg.astype(np.int32),
                        "col": c_neg.astype(np.int32),
                        "burned": np.zeros_like(r_neg, dtype=np.uint8),
                    }
                )
            )

    if not pos_list and not neg_list:
        raise RuntimeError(
            f"[Cluster {cluster_id}] Không thu được pixel nào (pos hoặc neg) "
            f"trong split='{split}'."
        )

    if pos_list:
        pos_df = pd.concat(pos_list, ignore_index=True)
    else:
        print(f"[Cluster {cluster_id}] WARNING: không có pixel cháy (pos) nào.")
        pos_df = pd.DataFrame(
            columns=["cluster_id", "year", "fire_id", "date",
                     "path", "height", "width", "row", "col", "burned"]
        )

    if neg_list:
        neg_df = pd.concat(neg_list, ignore_index=True)
    else:
        print(f"[Cluster {cluster_id}] WARNING: không có pixel không cháy (neg) nào.")
        neg_df = pd.DataFrame(
            columns=["cluster_id", "year", "fire_id", "date",
                     "path", "height", "width", "row", "col", "burned"]
        )

    total_pos_raw = len(pos_df)
    total_neg_raw = len(neg_df)
    print(
        f"[Cluster {cluster_id}] Tổng tâm patch hợp lệ (FULL IMAGE, trước sampling): "
        f"pos={total_pos_raw}, neg={total_neg_raw}"
    )

    # Đảm bảo cột burned đúng kiểu 0/1
    if not pos_df.empty:
        pos_df["burned"] = 1
    if not neg_df.empty:
        neg_df["burned"] = 0

    # ----------------- TẮT SAMPLING NEG/POS (MẶC ĐỊNH) -----------------
    # Nếu muốn bật lại sampling neg/pos theo event:
    # đặt NEG_PER_POS_PATCH > 0 hoặc truyền neg_per_pos > 0 khi gọi hàm.
    if (
        False
        and (not pos_df.empty)
        and (not neg_df.empty)
        and neg_per_pos is not None
        and neg_per_pos > 0
    ):
        # Đoạn này disable bằng điều kiện False ở đầu if.
        # Giữ lại code để sau này nếu cần có thể bật lại sampling theo event.
        sampled_neg_list: List[pd.DataFrame] = []

        events_with_pos = pos_df[["year", "fire_id"]].drop_duplicates()

        for _, er in events_with_pos.iterrows():
            y_ev = int(er["year"])
            fid_ev = er["fire_id"]

            pos_ev = pos_df[(pos_df["year"] == y_ev) & (pos_df["fire_id"] == fid_ev)]
            neg_ev = neg_df[(neg_df["year"] == y_ev) & (neg_df["fire_id"] == fid_ev)]

            if pos_ev.empty or neg_ev.empty:
                continue

            n_pos_ev = len(pos_ev)
            target_neg_ev = int(round(neg_per_pos * n_pos_ev))

            if target_neg_ev <= 0:
                continue

            if target_neg_ev >= len(neg_ev):
                sampled_neg_list.append(neg_ev)
            else:
                sampled_neg_list.append(
                    neg_ev.sample(
                        n=target_neg_ev,
                        random_state=RANDOM_STATE,
                        replace=False,
                    )
                )

        if sampled_neg_list:
            neg_df = pd.concat(sampled_neg_list, ignore_index=True)
        else:
            print(
                f"[Cluster {cluster_id}] WARNING: sampling neg theo event thất bại, "
                "giữ toàn bộ neg_df."
            )

    # -------------------------------------------------------------------

    all_df = pd.concat([pos_df, neg_df], ignore_index=True)

    keep_cols = [
        "cluster_id",
        "year",
        "fire_id",
        "date",
        "path",
        "height",
        "width",
        "row",
        "col",
        "burned",
    ]
    all_df = all_df[keep_cols]

    # Giới hạn tổng số patch nếu cần (max_patches) – optional
    if max_patches is not None and max_patches > 0 and len(all_df) > max_patches:
        print(
            f"[Cluster {cluster_id}] Số patch={len(all_df)} > max_patches={max_patches}, "
            "sẽ sample ngẫu nhiên để giới hạn."
        )
        all_df = all_df.sample(
            n=max_patches,
            random_state=RANDOM_STATE,
            replace=False,
        )

    # Shuffle để tránh bias theo từng file
    patch_df = all_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(
        drop=True
    )

    total_pos = int((patch_df["burned"] == 1).sum())
    total_neg = int((patch_df["burned"] == 0).sum())
    pos_rate = patch_df["burned"].mean() if len(patch_df) > 0 else 0.0

    print(
        f"[Cluster {cluster_id}] SAU (KHÔNG) SAMPLING: "
        f"total={len(patch_df)}, pos={total_pos}, neg={total_neg}, "
        f"pos_rate={pos_rate:.6f}"
    )

    # Inventory: mỗi snapshot 1 dòng
    inv_df = (
        patch_df[["year", "fire_id", "date", "path"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    print(
        f"[Cluster {cluster_id}] Build patch_df xong: {len(patch_df)} patch, "
        f"inventory={len(inv_df)} snapshot."
    )

    return patch_df, inv_df


# ========================================================================
#  DATASET PATCH TỪ PATCH_INDEX + INVENTORY
# ========================================================================

class PatchDatasetFromPatchIndex(Dataset):
    """
    Dataset đọc patch từ patch_df (patch index) + inventory_df.
    Mỗi sample:
        X: tensor [C, K, K]
        y: scalar {0,1}

    QUAN TRỌNG:
    - _load_snapshot dùng normalize_raster_01 -> đúng với lúc suy luận Ft_map
      toàn ảnh.
    - feature_indices dùng để đảm bảo input channel cho Ft khi train
      trùng với khi inference (trong CA / Ft_map).
    """

    def __init__(
        self,
        patch_df: pd.DataFrame,
        inventory_df: pd.DataFrame,
        patch_size: int = PATCH_SIZE,
        snapshot_col: str = "path",
        feature_indices: Optional[List[int]] = None,
        cache_snapshots: bool = True,
    ):
        super().__init__()

        self.patch_df = patch_df.reset_index(drop=True).copy()
        self.inv_df = inventory_df.copy()
        self.patch_size = int(patch_size)
        self.snapshot_col = snapshot_col
        self.cache_snapshots = cache_snapshots

        if "burned" in self.patch_df.columns:
            self.patch_df["burned"] = self.patch_df["burned"].astype(int)
        else:
            raise ValueError("patch_df phải có cột 'burned'.")

        if feature_indices is None:
            self.feature_indices = list(range(N_BANDS))
        else:
            self.feature_indices = list(feature_indices)

        if snapshot_col not in self.inv_df.columns:
            raise ValueError(
                f"inventory_df không có cột '{snapshot_col}'. "
                f"Các cột hiện có: {list(self.inv_df.columns)}"
            )

        for col in ["year", "fire_id", "date"]:
            if col not in self.inv_df.columns:
                raise ValueError(f"inventory_df phải có cột '{col}'.")

        self.inv_df["year"] = self.inv_df["year"].astype(int)
        self.inv_index = (
            self.inv_df.set_index(["year", "fire_id", "date"]).sort_index()
        )

        self._snapshot_cache: Dict[Tuple[int, str, str], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.patch_df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.patch_df.iloc[idx]

        year = int(row["year"])
        fire_id = row["fire_id"]
        date = row["date"]
        r = int(row["row"])
        c = int(row["col"])
        burned = int(row["burned"])

        x_full = self._load_snapshot(year, fire_id, date)

        patch = self._extract_patch(x_full, r, c, self.patch_size)
        patch = patch[..., self.feature_indices]

        x = torch.from_numpy(patch).permute(2, 0, 1).float()
        y = torch.tensor(burned, dtype=torch.float32)

        return x, y

    def _load_snapshot(self, year: int, fire_id: str, date: str) -> np.ndarray:
        key = (year, fire_id, date)

        if self.cache_snapshots and key in self._snapshot_cache:
            return self._snapshot_cache[key]

        try:
            inv_row = self.inv_index.loc[key]
        except KeyError:
            raise KeyError(
                f"Không tìm thấy (year={year}, fire_id={fire_id}, date={date}) "
                f"trong inventory."
            )

        path = Path(inv_row[self.snapshot_col]).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy snapshot file: {path}")

        if path.suffix.lower() == ".npy":
            x_full = np.load(path).astype(np.float32)
            if x_full.ndim == 3 and x_full.shape[0] == N_BANDS:
                x_full = np.moveaxis(x_full, 0, -1)
            x_full = np.nan_to_num(x_full, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            with rasterio.open(path) as src:
                arr = src.read().astype(np.float32)
                nodata = src.nodata

            if nodata is not None:
                arr[arr == nodata] = np.nan

            x_full = np.moveaxis(arr, 0, -1)
            # QUAN TRỌNG: cùng normalize_raster_01 như khi train patch
            x_full = normalize_raster_01(x_full)

        if x_full.ndim != 3:
            raise ValueError(
                f"Snapshot {path} phải có shape [H,W,C], hiện tại: {x_full.shape}"
            )

        if x_full.shape[2] != N_BANDS:
            print(
                f"[WARN] Snapshot {path} có C={x_full.shape[2]} khác N_BANDS={N_BANDS}, "
                "sẽ cắt/đệm cho khớp."
            )
            if x_full.shape[2] > N_BANDS:
                x_full = x_full[:, :, :N_BANDS]
            else:
                pad_c = N_BANDS - x_full.shape[2]
                pad_arr = np.zeros((*x_full.shape[:2], pad_c), dtype=np.float32)
                x_full = np.concatenate([x_full, pad_arr], axis=2)

        x_full = np.nan_to_num(x_full, nan=0.0, posinf=0.0, neginf=0.0)

        if self.cache_snapshots:
            self._snapshot_cache[key] = x_full

        return x_full

    @staticmethod
    def _extract_patch(x_full: np.ndarray, r: int, c: int, k: int) -> np.ndarray:
        H, W, C = x_full.shape
        half = k // 2

        r0 = r - half
        c0 = c - half
        r1 = r0 + k
        c1 = c0 + k

        pad_top = max(0, -r0)
        pad_left = max(0, -c0)
        pad_bottom = max(0, r1 - H)
        pad_right = max(0, c1 - W)

        r0_clamp = max(0, r0)
        c0_clamp = max(0, c0)
        r1_clamp = min(H, r1)
        c1_clamp = min(W, c1)

        patch = x_full[r0_clamp:r1_clamp, c0_clamp:c1_clamp, :]

        if any([pad_top, pad_bottom, pad_left, pad_right]):
            patch = np.pad(
                patch,
                pad_width=((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=0.0,
            )

        if patch.shape[0] != k or patch.shape[1] != k:
            raise ValueError(
                f"Patch sau pad phải ({k},{k}), hiện tại {patch.shape[:2]}."
            )

        return patch


# ========================================================================
#  BUILD DATALOADERS CHO 1 CỤM (SPLIT TRAIN, VAL NỘI BỘ)
# ========================================================================

def build_dataloaders_for_cluster(
    cluster_id: int,
    patch_df_all: pd.DataFrame,
    inv_df: pd.DataFrame,
    patch_size: int = PATCH_SIZE,
    val_ratio: float = 0.2,
    min_samples_for_val: int = 50,
    snapshot_col: str = "path",
    feature_indices: Optional[List[int]] = None,
    verbose: bool = True,
):
    """
    Chia train/val nội bộ cho 1 cụm, trả về:
        df_tr, df_val, dl_tr, dl_val

    Vẫn dùng WeightedRandomSampler cho train để cân bằng lớp theo epoch
    + boost thêm cho positive.

    QUAN TRỌNG:
    - feature_indices phải khớp với cấu hình Ft lúc train/inference (bỏ BAND_FIRE).
    - patch_df_all đã bao gồm TẤT CẢ pos+neg trên toàn ảnh (no sampling).
    """
    df_c = patch_df_all.loc[patch_df_all["cluster_id"] == cluster_id].copy()
    n_samples = len(df_c)

    if n_samples == 0:
        raise RuntimeError(f"Cluster {cluster_id} không có patch nào.")

    df_c["burned"] = df_c["burned"].astype(int)
    idx_all = np.arange(n_samples)

    if n_samples < min_samples_for_val:
        idx_tr = idx_all
        idx_val = np.array([], dtype=int)
    else:
        y = df_c["burned"].to_numpy()
        try:
            idx_tr, idx_val = train_test_split(
                idx_all,
                test_size=val_ratio,
                random_state=RANDOM_STATE,
                stratify=y,
            )
        except ValueError:
            if verbose:
                print(
                    f"[Cluster {cluster_id}] Chỉ có một lớp burned, "
                    "không thể stratify -> split random."
                )
            idx_tr, idx_val = train_test_split(
                idx_all,
                test_size=val_ratio,
                random_state=RANDOM_STATE,
                stratify=None,
            )

    df_tr = df_c.iloc[idx_tr].reset_index(drop=True)
    df_val = df_c.iloc[idx_val].reset_index(drop=True)

    if verbose:
        msg = (
            f"[Cluster {cluster_id}] "
            f"train={len(df_tr)}, val={len(df_val)}, "
            f"pos_rate_tr={df_tr['burned'].mean():.6f}"
        )
        if len(df_val) > 0:
            msg += f", pos_rate_val={df_val['burned'].mean():.6f}"
        print(msg)

    # --------- DATASET + SAMPLER TRAIN ----------
    ds_tr = PatchDatasetFromPatchIndex(
        df_tr,
        inv_df,
        patch_size=patch_size,
        snapshot_col=snapshot_col,
        feature_indices=feature_indices,
    )

    # WeightedRandomSampler để cân bằng lớp theo epoch + boost positive
    y_tr = df_tr["burned"].to_numpy()
    class_sample_count = np.bincount(y_tr, minlength=2).astype(np.float32)  # [neg, pos]
    class_sample_count = np.maximum(class_sample_count, 1.0)

    # weight_class ∝ 1 / count
    weight_per_class = class_sample_count.sum() / (2.0 * class_sample_count)
    # Boost thêm cho lớp positive (1)
    if len(weight_per_class) > 1:
        weight_per_class[1] *= POS_SAMPLER_BOOST

    sample_weights = weight_per_class[y_tr]

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    dl_tr = DataLoader(
        ds_tr,
        batch_size=BATCH_SIZE,
        sampler=sampler,        # dùng sampler thay vì shuffle
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    dl_val = None
    if len(df_val) > 0:
        ds_val = PatchDatasetFromPatchIndex(
            df_val,
            inv_df,
            patch_size=patch_size,
            snapshot_col=snapshot_col,
            feature_indices=feature_indices,
        )
        dl_val = DataLoader(
            ds_val,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
        )

    return df_tr, df_val, dl_tr, dl_val
