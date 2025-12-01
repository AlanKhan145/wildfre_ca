#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Cấu hình chung cho pipeline Wildfire – Ft-Transformer + CA-Transformer (version 10).

- Dùng cho:
    + data_io.py
    + ft_stage.py / ft_module/*
    + ca_stage.py / ca_module/*

- Tập trung:
    + Đường dẫn cố định (WS_ROOT, PREP_ROOT, OUT_ROOT, ...)
    + Cấu hình WandB cho EXP v10
    + Hyper-parameters chung (DEVICE, PATCH_SIZE, BATCH_SIZE, ...)
    + Đường dẫn Ft / CA theo EXP_GROUP / EXP_VERSION
"""

import os
from pathlib import Path

import numpy as np
import torch
import wandb

# ============================================================
#  CỜ ĐIỀU KHIỂN PIPELINE
# ============================================================
# STEP 1: Train Ft-Transformer theo cụm (patch-level)
RUN_STEP_1_TRAIN_FT       = True

# STEP 2: Load Ft-models từ summary / thư mục cụm
RUN_STEP_2_LOAD_FT_MODELS = True

# STEP 3: Đánh giá Ft_map trên toàn bộ fire train (Ft-eval stage)
RUN_STEP_3_FT_EVAL        = True

# STEP 4: CA-Transformer (tối ưu / train mô hình CA theo cụm)
#   - Nếu dùng Optuna rule-based: tối ưu tham số CA (kể cả threshold Ft_map)
#   - Nếu dùng model-based CA: train CA model theo cụm
RUN_STEP_4_OPTIMIZE_CA    = True

# ============================================================
#  WandB CẤU HÌNH (VERSION 10)
# ============================================================
WANDB_PROJECT = "wildfire_ca_clusters_v10"
WANDB_ENTITY  = None  # nếu dùng team, điền tên entity vào đây
WANDB_MODE    = os.getenv("WANDB_MODE", "online")  # "online" / "offline" / "disabled"

os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_MODE"]    = WANDB_MODE
os.environ["WANDB_CONSOLE"] = "wrap"
if WANDB_ENTITY is not None:
    os.environ["WANDB_ENTITY"] = WANDB_ENTITY

try:
    wandb.login()
    print(f"[WandB] Login OK. MODE={WANDB_MODE}, PROJECT={WANDB_PROJECT}")
except Exception as e:
    print(f"[WandB] Không login được WandB, chuyển sang MODE='disabled'. Err = {e}")
    os.environ["WANDB_MODE"] = "disabled"

# ============================================================
#  CẤU HÌNH NGẪU NHIÊN & THIẾT BỊ
# ============================================================
RANDOM_STATE = 3407
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = torch.cuda.is_available()
NUM_WORKERS = 2 if torch.cuda.is_available() else 0

# Batch size dùng cho Ft-Transformer (train patch-level)
BATCH_SIZE = 256

# Patch size K (cho Ft map & patch index)
PATCH_SIZE = 25

print("DEVICE:", DEVICE)

# ============================================================
#  ĐƯỜNG DẪN DỰ ÁN CHÍNH
# ============================================================
PROJECT_ROOT = Path("/home/hungvu/code/khanh/wildfire-gnn").resolve()

WS_ROOT   = (PROJECT_ROOT / "data" / "WildfireSpreadTS").resolve()
PREP_ROOT = (PROJECT_ROOT / "data_prepared_wildfirets").resolve()
OUT_ROOT  = (PROJECT_ROOT / "outputs").resolve()

CSV_DIR  = PREP_ROOT / "csv"
VIS_ROOT = OUT_ROOT / "data_visual"

JSON_PATH         = VIS_ROOT / "data_understanding_wildfirets.json"
PATCH_INDEX_TRAIN = CSV_DIR / f"patch_index_train_K{PATCH_SIZE}.csv"
INVENTORY_PATH    = CSV_DIR / "scene_inventory.csv"

# Đảm bảo thư mục tồn tại
PREP_ROOT.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)
VIS_ROOT.mkdir(parents=True, exist_ok=True)

# ============================================================
#  CẤU TRÚC THƯ MỤC CA-TRANSFORMER v10
# ============================================================
CA_BASE_DIR = OUT_ROOT / "ca_transformer_by_cluster"

# Nhóm experiment + tên phiên bản
EXP_GROUP       = "exp10"
EXP_BASE_NAME   = "simulation15medium"      # giữ nguyên base name, đổi version
EXP_VERSION     = "v10"
EXPERIMENT_NAME = f"{EXP_BASE_NAME}_{EXP_VERSION}"   # vd: "simulation15medium_v10"

# outputs/ca_transformer_by_cluster/exp10/simulation15medium_v10
EXPERIMENT_ROOT = CA_BASE_DIR / EXP_GROUP / EXPERIMENT_NAME
EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)

# -------- Ft-Transformer (train patch model) ----------
# outputs/.../ft/cluster_XX/...
FT_ROOT = EXPERIMENT_ROOT / "ft"
FT_ROOT.mkdir(parents=True, exist_ok=True)

# Thư mục cho từng cụm Ft (cluster_XX/...)
FT_CLUSTER_OUT = FT_ROOT

# CSV tổng hợp kết quả Ft theo cụm (nếu còn dùng)
FT_SUMMARY_CSV = FT_ROOT / f"{EXPERIMENT_NAME}_ft_cluster_summary.csv"
SUMMARY_PATH   = FT_SUMMARY_CSV  # alias cho code cũ

# -------- CA-Transformer (rule / model per cluster) -------------
# outputs/.../ca/cluster_XX/...
CA_ROOT = EXPERIMENT_ROOT / "ca"
CA_ROOT.mkdir(parents=True, exist_ok=True)

# Thư mục lưu rule / model / metrics per-cluster (cluster_XX/...)
CA_CLUSTER_RULE_ROOT   = CA_ROOT
CA_CLUSTER_SUMMARY_CSV = CA_ROOT / "cluster_ca_summary.csv"

# -------- CA Param Model (mô hình sinh tham số CA) -------------
# Dùng cho ca_module mới: model dự đoán n_steps, theta, ... theo fire/cluster
CA_PARAM_MODEL_DIR  = EXPERIMENT_ROOT / "ca_param_model"
CA_PARAM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
CA_PARAM_MODEL_PATH = CA_PARAM_MODEL_DIR / "ca_param_model.pt"

print("WS_ROOT            :", WS_ROOT)
print("PREP_ROOT          :", PREP_ROOT)
print("OUT_ROOT           :", OUT_ROOT)
print("CA_BASE_DIR        :", CA_BASE_DIR)
print("EXPERIMENT_ROOT    :", EXPERIMENT_ROOT)
print("FT_ROOT            :", FT_ROOT)
print("CA_ROOT            :", CA_ROOT)
print("EXPERIMENT_NAME    :", EXPERIMENT_NAME)
print("CA_PARAM_MODEL_DIR :", CA_PARAM_MODEL_DIR)
print("CA_PARAM_MODEL_PATH:", CA_PARAM_MODEL_PATH)

# ============================================================
#  THÔNG TIN BANDS (FULL RASTER)
# ============================================================
FEATURE_NAMES_FULL = [
    "VIIRS band M11",
    "VIIRS band I2",
    "VIIRS band I1",
    "NDVI",
    "EVI2",
    "Total precipitation",
    "Wind speed",
    "Wind direction",
    "Minimum temperature",
    "Maximum temperature",
    "Energy release component",
    "Specific humidity",
    "Slope",
    "Aspect",
    "Elevation",
    "Palmer drought severity index (PDSI)",
    "Landcover class",
    "Forecast: Total precipitation",
    "Forecast: Wind speed",
    "Forecast: Wind direction",
    "Forecast: Temperature",
    "Forecast: Specific humidity",
    "Active fire",
]

# Số band trong raster gốc (bao gồm cả Active fire)
N_BANDS     = len(FEATURE_NAMES_FULL)
BAND_FIRE   = FEATURE_NAMES_FULL.index("Active fire")
BAND_SLOPE  = FEATURE_NAMES_FULL.index("Slope")
BAND_ASPECT = FEATURE_NAMES_FULL.index("Aspect")
BAND_ELEV   = FEATURE_NAMES_FULL.index("Elevation")

# Tên features tương ứng cho CA / Ft (kiểu "snake_case") – FULL 23 band
FEATURE_NAMES_CA = [
    "viirs_m11",
    "viirs_i2",
    "viirs_i1",
    "ndvi",
    "evi2",
    "total_precip",
    "wind_speed",
    "wind_direction",
    "tmin",
    "tmax",
    "erc",
    "specific_humidity",
    "slope",
    "aspect",
    "elevation",
    "pdsi",
    "landcover",
    "fc_total_precip",
    "fc_wind_speed",
    "fc_wind_dir",
    "fc_temp",
    "fc_specific_humidity",
    "active_fire",
]
assert len(FEATURE_NAMES_CA) == N_BANDS, "FEATURE_NAMES_CA phải trùng số band FULL"

# ====== FIX CHO Ft: bỏ 'active_fire' khỏi input Ft (22 kênh) ======
FEATURE_NAMES_FT = [name for name in FEATURE_NAMES_CA if name != "active_fire"]
N_BANDS_FT       = len(FEATURE_NAMES_FT)   # = 22

# ============================================================
#  NEIGHBOURS CHO CA (8-neighbourhood)
# ============================================================
NEI = [
    (-1, -1), (-1, 0), (-1, 1),
    ( 0, -1),          ( 0, 1),
    ( 1, -1), ( 1, 0), ( 1, 1),
]

# ============================================================
#  OPTUNA CHO CA (PER CLUSTER) – rule-based CA v10
# ============================================================
# v10: vẫn tối ưu theo cụm, có thể tối ưu thêm threshold Ft_map, tham số môi trường, ...
N_TRIALS_CA_CLUSTER = 40  # chỉnh tăng/giảm theo tài nguyên (GPU/CPU/time)
