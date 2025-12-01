# ca_module/data.py
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio

from config import BAND_FIRE, FEATURE_NAMES_CA, WS_ROOT
from ft_module.dataset import load_event_split_table


# ======================================================================
#  DATA CLASS CHO 1 VỤ CHÁY
# ======================================================================

@dataclass
class FireCAData:
    """
    Thông tin & dữ liệu cho 1 vụ cháy dùng cho CA-Transformer.
    """
    year: int
    fire_id: str
    split: str              # "train" / "val" / "test"
    cluster_id: int
    repr_date: str
    repr_path: Path
    maps: Dict[str, Optional[np.ndarray]]  # ndvi, tmax, slope, wind_u, wind_v, ...
    gt_final: np.ndarray                   # [H,W] union tất cả ngày cháy
    fire_seq: np.ndarray                   # [T,H,W] mask cháy theo từng ngày
    tif_paths: List[Path]                  # list các snapshot .tif theo thời gian


# ----------------------------------------------------------------------
# Helpers quét scene & GT
# ----------------------------------------------------------------------
def _list_fire_scenes(year: int, fire_id: str) -> List[Path]:
    """
    Trả về list tất cả file .tif của 1 vụ cháy trong WS_ROOT/year/fire_id.
    """
    fire_dir = WS_ROOT / f"{year}" / str(fire_id)
    if not fire_dir.is_dir():
        raise FileNotFoundError(
            f"_list_fire_scenes: không tìm thấy thư mục {fire_dir}"
        )

    tif_paths = sorted(fire_dir.glob("*.tif"))
    if not tif_paths:
        raise FileNotFoundError(
            f"_list_fire_scenes: không tìm thấy .tif nào trong {fire_dir}"
        )

    return tif_paths


def load_full_fire_final_mask_and_repr(
    year: int,
    fire_id: str,
) -> Tuple[np.ndarray, Path, str]:
    """
    Từ (year, fire_id) trong WS_ROOT:
      - Lấy union mask cháy cuối cùng (tất cả ngày) -> gt_final [H,W].
      - Chọn 1 snapshot đại diện có số pixel cháy nhiều nhất -> repr_path, repr_date.
    """
    tif_paths = _list_fire_scenes(year, fire_id)

    # Lấy kích thước ảnh từ snapshot đầu
    with rasterio.open(tif_paths[0]) as src0:
        H, W = src0.height, src0.width
    final_mask = np.zeros((H, W), np.uint8)

    best_burned = -1
    best_path: Path = tif_paths[0]
    best_date: str = tif_paths[0].stem

    for p in tif_paths:
        with rasterio.open(p) as src:
            fire_raw = src.read(BAND_FIRE + 1).astype(np.float32)

        burned = np.where(
            np.isfinite(fire_raw) & (fire_raw > 0),
            1,
            0,
        ).astype(np.uint8)

        cnt = int(burned.sum())
        final_mask |= burned

        if cnt > best_burned:
            best_burned = cnt
            best_path = p
            best_date = p.stem

    return final_mask, best_path, best_date


def load_fire_sequence(
    year: int,
    fire_id: str,
) -> Tuple[np.ndarray, List[Path]]:
    """
    Đọc toàn bộ snapshot .tif của vụ cháy và tạo chuỗi GT theo thời gian.

    Trả về:
        fire_seq : [T,H,W] mask cháy (0/1) cho từng ngày
        tif_paths: list Path theo thứ tự thời gian
    """
    tif_paths = _list_fire_scenes(year, fire_id)
    seq_list: List[np.ndarray] = []

    for p in tif_paths:
        with rasterio.open(p) as src:
            fire_raw = src.read(BAND_FIRE + 1).astype(np.float32)

        burned = np.where(
            np.isfinite(fire_raw) & (fire_raw > 0),
            1,
            0,
        ).astype(np.uint8)

        seq_list.append(burned)

    fire_seq = np.stack(seq_list, axis=0).astype(np.uint8)  # [T,H,W]
    return fire_seq, tif_paths


# ----------------------------------------------------------------------
# Load band & build maps cho CA
# ----------------------------------------------------------------------
def load_band_dict_from_tif(tif_path: Path) -> Dict[str, np.ndarray]:
    """
    Đọc 1 raster GeoTIFF thành dict band_name -> array [H,W].
    """
    with rasterio.open(tif_path) as src:
        arr = src.read().astype(np.float32)

    n_bands = arr.shape[0]
    if n_bands != len(FEATURE_NAMES_CA):
        raise ValueError(
            f"{tif_path}: có {n_bands} band, mong đợi {len(FEATURE_NAMES_CA)}"
        )

    band_dict: Dict[str, np.ndarray] = {}
    for i, name in enumerate(FEATURE_NAMES_CA):
        band_dict[name] = arr[i]

    return band_dict


def build_ca_maps_from_bands(
    bands: Dict[str, np.ndarray]
) -> Dict[str, Optional[np.ndarray]]:
    """
    Từ band_dict -> các map cần cho CA: NDVI, nhiệt độ, độ dốc, gió,...
    """
    ndvi   = bands.get("ndvi")
    precip = bands.get("total_precip")
    tmin   = bands.get("tmin")
    tmax   = bands.get("tmax")
    erc    = bands.get("erc")
    sphum  = bands.get("specific_humidity")
    slope  = bands.get("slope")
    elev   = bands.get("elevation")
    wspd   = bands.get("wind_speed")
    wdir   = bands.get("wind_direction")

    if wspd is not None and wdir is not None:
        rad = np.deg2rad(wdir.astype(np.float32))
        wu = wspd * np.cos(rad)
        wv = wspd * np.sin(rad)
    else:
        wu = None
        wv = None

    return {
        "ndvi":      ndvi,
        "precip":    precip,
        "tmin":      tmin,
        "tmax":      tmax,
        "erc":       erc,
        "humidity":  sphum,
        "slope":     slope,
        "elevation": elev,
        "wind_u":    wu,
        "wind_v":    wv,
    }


# ----------------------------------------------------------------------
# Build FireCAData trực tiếp từ WS_ROOT + event_split
# ----------------------------------------------------------------------
def prepare_fire_ca_data_for_one_fire(
    year: int,
    fire_id: str,
    split: str,
    cluster_id: int,
) -> FireCAData:
    """
    Từ (year, fire_id, split, cluster_id) tạo FireCAData cho 1 vụ cháy.
    - Không còn dùng INV_DF / EVENT2CLUSTER nữa.
    - Quét trực tiếp WS_ROOT/year/fire_id/*.tif.
    """
    gt_final, repr_path, repr_date = load_full_fire_final_mask_and_repr(year, fire_id)
    fire_seq, tif_paths = load_fire_sequence(year, fire_id)
    band_dict = load_band_dict_from_tif(repr_path)
    maps = build_ca_maps_from_bands(band_dict)

    print(
        f"[FireCAData] {split.upper()} {year}/{fire_id} | "
        f"cluster_id={cluster_id} | repr_date={repr_date} | {repr_path.name}"
    )
    print(
        f"  -> #snapshot = {fire_seq.shape[0]}, "
        f"final burned pixels (union): {int(gt_final.sum())}"
    )

    return FireCAData(
        year=int(year),
        fire_id=str(fire_id),
        split=split,
        cluster_id=int(cluster_id),
        repr_date=repr_date,
        repr_path=repr_path,
        maps=maps,
        gt_final=gt_final,
        fire_seq=fire_seq,
        tif_paths=tif_paths,
    )


# ----------------------------------------------------------------------
# Chọn danh sách vụ cháy theo cụm từ event_split_csv
# ----------------------------------------------------------------------
def pick_fires_for_cluster(
    cid: int,
    split: str,
    min_burned: int = 0,
) -> List[Tuple[int, str]]:
    """
    Lấy list (year, fire_id) cho 1 cụm & 1 split ("train"/"val"/"test")
    dựa trên event_split_csv (load_event_split_table).
    - min_burned giữ lại để tương thích, sẽ lọc sau khi đã tính GT nếu cần.
    """
    assert split in {"train", "val", "test"}

    df_all = load_event_split_table()
    df = df_all[
        (df_all["cluster_id"] == cid) &
        (df_all["split"] == split)
    ].copy()

    if df.empty:
        print(
            f"[Pick fires] cluster={cid}, split={split}, min_burned={min_burned} "
            f"-> 0 fire (từ event_split_csv)."
        )
        return []

    df = df.sort_values(["year", "fire_id"])
    print(
        f"[Pick fires] cluster={cid}, split={split}, min_burned={min_burned} "
        f"-> {len(df)} fire (từ event_split_csv)."
    )

    return [(int(r.year), str(r.fire_id)) for _, r in df.iterrows()]


def build_fire_data_for_cluster(
    cid: int,
    min_burned: int = 0,
) -> Dict[str, List[FireCAData]]:
    """
    Xây dict {"train": [...], "val": [...], "test": [...]} cho 1 cụm.
    - Hoàn toàn dựa vào event_split_csv.
    - Nếu min_burned > 0 sẽ lọc sau khi đã tính GT_final (dựa trên số pixel cháy).
    """
    cluster_splits: Dict[str, List[FireCAData]] = {"train": [], "val": [], "test": []}

    for split in ["train", "val", "test"]:
        fire_keys = pick_fires_for_cluster(cid, split, min_burned=min_burned)
        for year, fid in fire_keys:
            try:
                fd = prepare_fire_ca_data_for_one_fire(year, fid, split, cid)
            except Exception as e:
                print(
                    f"[build_fire_data_for_cluster] BỎ QUA fire {year}/{fid} "
                    f"(split={split}, cluster={cid}) do lỗi: {e}"
                )
                continue

            if (min_burned > 0) and (fd.gt_final.sum() < min_burned):
                # Lọc các vụ cháy quá nhỏ nếu muốn
                continue

            cluster_splits[split].append(fd)

    return cluster_splits
