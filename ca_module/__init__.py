# ca_module/__init__.py
"""
High-level API cho CA-Transformer, dùng trong ca_stage.py.

Module này gom các hàm / lớp thường dùng:
- Xây dữ liệu FireCAData theo cụm, theo fire.
- Chuẩn hoá + mask nhiên liệu + tạo nhiễu RA.
- Suy luận Ft-map + gió.
- Tính env_factor (hazard từ Ft_map + gió).
- Luật CA-Transformer (lan truyền xác suất).
- Hàm metric cho kết quả cháy.
- Mô hình CAParamNet dự đoán tham số CA cho từng vụ cháy.
"""

from .data import (
    FireCAData,
    prepare_fire_ca_data_for_one_fire,
    build_fire_data_for_cluster,
    pick_fires_for_cluster,
)

from .norm import (
    robust_scale_01,
    normalize_raster_01_ca,
    to01,
    flammable_mask,
    sample_RA,
    kmeans_seeds_from_GT,
)

from .ft_wind import (
    FT_MAP_CACHE,
    WIND_PROJ_CACHE,
    infer_Ft_map_for_fire,
    compute_wind_proj_from_maps,
    precompute_ft_and_wind_for_fire_list,
    load_ft_models_per_cluster,
)

from .env import (
    compute_env_factor,
    ft_prob_to_hazard,
    get_theta_ft_for_cluster,
)

from .rule import run_transformer_ca_for_fire

from .metrics import (
    boundary_length,
    scores_pos_heavy,
)

from .param_model import (
    CAParamSpec,
    CAParamNet,
    CA_PARAM_SPECS,
    PARAM_NAMES,
    build_meta_features_for_fire,
    predict_ca_params_for_fire,
    run_ca_with_param_model,
)

__all__ = [
    # data
    "FireCAData",
    "prepare_fire_ca_data_for_one_fire",
    "build_fire_data_for_cluster",
    "pick_fires_for_cluster",
    # norm
    "robust_scale_01",
    "normalize_raster_01_ca",
    "to01",
    "flammable_mask",
    "sample_RA",
    "kmeans_seeds_from_GT",
    # Ft & Wind
    "FT_MAP_CACHE",
    "WIND_PROJ_CACHE",
    "infer_Ft_map_for_fire",
    "compute_wind_proj_from_maps",
    "precompute_ft_and_wind_for_fire_list",
    "load_ft_models_per_cluster",
    # Env factor
    "compute_env_factor",
    "ft_prob_to_hazard",
    "get_theta_ft_for_cluster",
    # CA rule
    "run_transformer_ca_for_fire",
    # Metrics
    "boundary_length",
    "scores_pos_heavy",
    # Param model
    "CAParamSpec",
    "CAParamNet",
    "CA_PARAM_SPECS",
    "PARAM_NAMES",
    "build_meta_features_for_fire",
    "predict_ca_params_for_fire",
    "run_ca_with_param_model",
]
