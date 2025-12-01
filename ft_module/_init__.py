# ft_module/__init__.py
"""
High-level API cho Ft-Transformer.

Khác bản cũ:
- KHÔNG còn phụ thuộc vào các file dữ liệu đã chuẩn bị sẵn
  (patch_index_*.csv, scene_inventory.csv).
- Mỗi cụm (cluster) sẽ tự chuẩn bị patch trực tiếp từ dữ liệu gốc WildfireSpreadTS
  dựa vào event_split_csv được chỉ ra trong JSON_PATH
  (data_understanding_wildfirets.json).

Nâng cấp:
- Sau khi train xong Ft theo cụm, có thể chạy đánh giá Ft_map full-image
  trên TẤT CẢ TRAIN fires của cụm đó (dùng chung hạ tầng của CA):
    + Suy luận Ft_map toàn ảnh cho từng fire.
    + Tính TP/FP/FN/TN, F1, IoU, F2, Tversky, Precision, Recall.
    + (Tuỳ chọn) dùng Optuna tối ưu theta_ft theo F2_cluster.
    + Lưu per-fire metrics + summary per-cluster dưới
      CA_CLUSTER_RULE_ROOT/cluster_XX/ft_map_eval.
"""

from .normalization import normalize_raster_01

from .dataset import (
    PatchDatasetFromPatchIndex,
    build_dataloaders_for_cluster,
    load_event_split_table,
    discover_clusters_for_split,
    build_patch_index_for_cluster,
)

from .model import (
    PatchTransformer,
    BCEDiceLoss,
    make_ft_model_and_loss,
    build_ft_model_for_inference,
)

from .train_all import (
    run_epoch_ft,
    train_ft_for_one_cluster,
    save_cluster_summary_map,
    train_all_ft_clusters,
)

from .inference import load_ft_model_map

# Đánh giá Ft_map full-image cho TRAIN fires theo cụm
from .ft_full_eval import (
    evaluate_ft_map_for_fires,
    eval_ft_for_cluster_train_fires,
)

__all__ = [
    # normalization
    "normalize_raster_01",
    # dataset / data prep
    "PatchDatasetFromPatchIndex",
    "build_dataloaders_for_cluster",
    "load_event_split_table",
    "discover_clusters_for_split",
    "build_patch_index_for_cluster",
    # model / loss
    "PatchTransformer",
    "BCEDiceLoss",
    "make_ft_model_and_loss",
    "build_ft_model_for_inference",
    # training
    "run_epoch_ft",
    "train_ft_for_one_cluster",
    "save_cluster_summary_map",
    "train_all_ft_clusters",
    # inference
    "load_ft_model_map",
    # full-image Ft_map eval
    "evaluate_ft_map_for_fires",
    "eval_ft_for_cluster_train_fires",
]
