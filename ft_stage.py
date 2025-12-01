# ft_stage.py
"""
Stage Ft: entry-point để:
- STEP 1: Train Ft-Transformer theo cụm (tự chuẩn bị patch từ dữ liệu gốc)
- STEP 2: Load Ft model map dùng cho CA
"""

from pathlib import Path
from typing import Dict

import torch

from config import DEVICE, FT_SUMMARY_CSV
from ft_module.train_all import train_all_ft_clusters
from ft_module.inference import load_ft_model_map
from ft_module.model import PatchTransformer


def run_ft_training_stage():
    """
    Chạy toàn bộ STEP 1: train Ft-Transformer theo cụm.
    Mỗi cụm sẽ tự chuẩn bị patch từ dữ liệu gốc WildfireSpreadTS.
    """
    return train_all_ft_clusters()


def build_ft_models_for_clusters(
    summary_csv: Path = FT_SUMMARY_CSV,
    device: torch.device = DEVICE,
) -> Dict[int, PatchTransformer]:
    """
    STEP 2: Load Ft model map cho các cụm.

    - Nếu không truyền danh sách cụm:
        + load_ft_model_map sẽ tự suy ra cluster_id từ summary_csv.
    """
    ft_model_map: Dict[int, PatchTransformer] = load_ft_model_map(
        summary_csv=summary_csv,
        device=device,
        clusters=None,  # để inference tự suy ra từ summary_csv
        verbose=True,
    )
    return ft_model_map


if __name__ == "__main__":
    # Chạy train Ft cho tất cả cụm (split=train)
    run_ft_training_stage()
