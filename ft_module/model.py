# ft_module/model.py
"""
Định nghĩa Ft-Transformer (PatchTransformer) + loss & tiện ích khởi tạo.

Thiết kế mới (Ft + GNN):
- PatchTransformer: nhận patch [B, C, K, K] -> logit [B].
    + Conv1x1: chiếu C band -> dim.
    + Grid-GNN trên lưới K×K (message passing theo 8-neighbor + self-loop).
    + TransformerEncoder trên chuỗi token (flatten từ lưới).
    + MLP head -> logit.

- BCEDiceLoss: kết hợp BCEWithLogits + (1 - Dice) để ưu tiên positive.

- make_ft_model_and_loss:
    + Nhận pos_rate (tỷ lệ pixel cháy trong train) để tính pos_weight.
    + Cho phép truyền in_ch (số kênh đầu vào) để linh hoạt với việc
      loại bớt band (ví dụ bỏ BAND_FIRE để tránh target leakage).
    + Nếu không truyền in_ch -> mặc định dùng N_BANDS - 1 (bỏ Active fire).

- build_ft_model_for_inference:
    + Tạo model với in_ch linh hoạt (mặc định = N_BANDS - 1, bỏ Active fire).
"""

from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import BinaryAUROC

from config import DEVICE, PATCH_SIZE, N_BANDS


# ======================================================================
#  0. GRID GNN LAYER TRÊN LƯỚI K×K
# ======================================================================


def _build_grid_adjacency(k: int, eight_neighbors: bool = True) -> torch.Tensor:
    """
    Xây adjacency matrix A cho lưới K×K (N = K*K node).

    - Node index i -> (r, c) với r = i // K, c = i % K.
    - Nối với láng giềng 4 hoặc 8 hướng + self-loop.
    - Chuẩn hoá theo hàng: A_hat[i, j] = A[i, j] / deg(i).

    Return
    ------
    A_hat : torch.Tensor [N, N], float32
    """
    N = k * k
    A = torch.zeros(N, N, dtype=torch.float32)

    def idx(rc: int, cc: int) -> int:
        return rc * k + cc

    neigh_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    neigh_8_extra = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    neigh = neigh_4 + (neigh_8_extra if eight_neighbors else [])

    for r in range(k):
        for c in range(k):
            i = idx(r, c)
            # self-loop
            A[i, i] = 1.0
            for dr, dc in neigh:
                rr = r + dr
                cc = c + dc
                if 0 <= rr < k and 0 <= cc < k:
                    j = idx(rr, cc)
                    A[i, j] = 1.0

    deg = A.sum(dim=1, keepdim=True)  # [N,1]
    deg = torch.clamp(deg, min=1.0)
    A_hat = A / deg
    return A_hat


class GridGraphConv(nn.Module):
    """
    GraphConv đơn giản trên lưới K×K (adjacency cố định).

    H' = σ( A_hat @ H @ W ), với:
        - H: [B, N, F_in]
        - A_hat: [N, N] (buffer)
        - W: Linear(F_in -> F_out)

    Dùng 8-neighbor + self-loop, chuẩn hoá theo hàng.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        k: int,
        eight_neighbors: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.k = k
        self.in_dim = in_dim
        self.out_dim = out_dim

        A_hat = _build_grid_adjacency(k, eight_neighbors=eight_neighbors)
        # Đăng ký thành buffer để tự động move sang GPU khi .to(device)
        self.register_buffer("A_hat", A_hat, persistent=False)

        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: [B, N, F_in]
        return: [B, N, F_out]
        """
        B, N, F_in = h.shape
        assert (
            N == self.k * self.k
        ), f"N={N} không khớp k*k={self.k * self.k} trong GridGraphConv."

        # [N,N] -> [B,N,N] để dùng bmm
        A = self.A_hat.unsqueeze(0).expand(B, -1, -1)  # [B, N, N]
        # message passing: A @ H
        agg = torch.bmm(A, h)  # [B, N, F_in]
        out = self.lin(agg)    # [B, N, F_out]
        return out


class GridGNNBlock(nn.Module):
    """
    Block GNN với residual + LayerNorm (kiểu Transformer block đơn giản):

    h_res = h
    h     = LayerNorm(h)
    h     = GNN(h)
    h     = ReLU(h)
    h     = Dropout(h)
    out   = h + h_res
    """

    def __init__(
        self,
        dim: int,
        k: int,
        dropout: float = 0.1,
        eight_neighbors: bool = True,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gconv = GridGraphConv(dim, dim, k=k, eight_neighbors=eight_neighbors)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: [B, N, dim]
        """
        h_res = h
        h = self.norm(h)
        h = self.gconv(h)
        h = F.relu(h, inplace=True)
        h = self.dropout(h)
        return h + h_res


# ======================================================================
#  1. PATCH TRANSFORMER (Ft + GNN)
# ======================================================================


class PatchTransformer(nn.Module):
    """
    Ft-Transformer + Grid-GNN: nhận patch [B, C, K, K] -> logit [B].

    Pipeline:
    - Conv1x1: [B, C, K, K] -> [B, dim, K, K]
    - Flatten: -> [B, N=K*K, dim]
    - (Optional) N block GNN trên lưới K×K.
    - TransformerEncoder: [B, N, dim]
    - Mean pool theo token: [B, dim]
    - MLP head: [B, 1] -> logit [B]
    """

    def __init__(
        self,
        in_ch: int,
        dim: int = 128,
        depth: int = 3,
        heads: int = 4,
        k: int = PATCH_SIZE,
        dropout: float = 0.1,
        use_gnn: bool = True,
        gnn_layers: int = 2,
        gnn_eight_neighbors: bool = True,
    ) -> None:
        super().__init__()
        self.k = k
        self.in_ch = in_ch
        self.dim = dim
        self.use_gnn = use_gnn

        # Chiếu C -> dim
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=1)

        # GNN block trên lưới K×K
        if use_gnn and gnn_layers > 0:
            self.gnn_blocks = nn.ModuleList(
                [
                    GridGNNBlock(
                        dim=dim,
                        k=k,
                        dropout=dropout,
                        eight_neighbors=gnn_eight_neighbors,
                    )
                    for _ in range(gnn_layers)
                ]
            )
        else:
            self.gnn_blocks = nn.ModuleList()

        # Transformer encoder trên chuỗi token
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        # Head MLP -> logit
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, K, K] (C = in_ch)
        return: logits [B]
        """
        B, C, H, W = x.shape
        assert (
            H == self.k and W == self.k
        ), f"Patch size mismatch: expect {self.k}, got {(H, W)}"
        assert (
            C == self.in_ch
        ), f"in_ch mismatch: model.in_ch={self.in_ch}, input C={C}"

        # [B, C, K, K] -> [B, dim, K, K]
        h = self.proj(x)
        # -> [B, N, dim]
        h = h.flatten(2).transpose(1, 2)  # N = K*K

        # GNN blocks (message passing trên lưới)
        for block in self.gnn_blocks:
            h = block(h)  # [B, N, dim]

        # Transformer encoder
        h = self.encoder(h)  # [B, N, dim]

        # Pool trung bình theo token
        h = h.mean(dim=1)  # [B, dim]

        logits = self.head(h).squeeze(-1)  # [B]
        return logits


# ======================================================================
#  2. BCE + DICE LOSS
# ======================================================================


class BCEDiceLoss(nn.Module):
    """
    Kết hợp BCEWithLogits + (1 - Dice score).

    Loss = w_bce * BCE + w_dice * (1 - Dice)

    - pos_weight: dùng cho BCE để xử lý mất cân bằng lớp.
    - Dice tính trên xác suất sigmoid(logits) và target nhị phân {0,1}.
    """

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: [B] hoặc [N]
        targets: [B] hoặc [N], giá trị {0,1} (float/long đều được)
        """
        targets = targets.view(-1)
        logits = logits.view(-1)

        # Chống NaN/inf trong logits
        if torch.isnan(logits).any():
            print("[WARN] NaN trong logits -> nan_to_num trước BCE/Dice")
            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)

        # BCE
        bce = self.bce(logits, targets)

        # Dice
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum()
        denom = probs.sum() + targets.sum() + self.eps
        dice_score = (2.0 * intersection + self.eps) / denom
        dice_loss = 1.0 - dice_score

        loss = self.bce_weight * bce + self.dice_weight * dice_loss

        if torch.isnan(loss):
            print(
                "[ERROR] Loss=NaN | "
                f"logits: min={logits.min().item():.3f}, max={logits.max().item():.3f}, "
                f"targets_mean={targets.mean().item():.3f}"
            )
            loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

        return loss


# ======================================================================
#  3. TIỆN ÍCH KHỞI TẠO MODEL + LOSS + METRIC
# ======================================================================


def _compute_pos_weight(pos_rate: float, eps: float = 1e-3) -> float:
    """
    Từ pos_rate (tỷ lệ positive trong train) -> pos_weight cho BCE.

    - Clamp pos_rate vào [eps, 1-eps] để tránh chia 0.
    - pos_weight ≈ (neg_rate / pos_rate) -> càng nhỏ pos_rate, pos_weight càng lớn.
    """
    pos_rate_clamped = float(min(max(pos_rate, eps), 1.0 - eps))
    neg_rate = 1.0 - pos_rate_clamped
    pos_weight_val = neg_rate / pos_rate_clamped
    return pos_weight_val


def make_ft_model_and_loss(
    pos_rate: float,
    in_ch: Optional[int] = None,
    use_gnn: bool = True,
    gnn_layers: int = 2,
) -> Tuple[PatchTransformer, torch.optim.Optimizer, nn.Module, BinaryAUROC]:
    """
    Tạo model Ft, optimizer, criterion, metric_auc dựa trên pos_rate (từ train set).

    Args
    ----
    pos_rate : float
        Tỷ lệ pixel cháy trong train (dùng để tính pos_weight).
    in_ch : Optional[int]
        Số kênh đầu vào của Ft. Nếu None -> dùng N_BANDS - 1
        (giả định đã bỏ band Active fire khỏi input Ft).
    use_gnn : bool
        Có dùng Grid-GNN trước Transformer hay không.
    gnn_layers : int
        Số block GNN (message passing) trên lưới K×K.

    Returns
    -------
    model : PatchTransformer
    optimizer : torch.optim.Optimizer
    criterion : BCEDiceLoss
    metric_auc : BinaryAUROC
    """
    if in_ch is None:
        # Mặc định: bỏ 1 band (Active fire) khỏi Ft input
        in_ch = N_BANDS - 1

    pos_weight_val = _compute_pos_weight(pos_rate)
    print(
        f"[Ft] pos_rate={pos_rate:.6f} -> pos_weight={pos_weight_val:.3f} "
        f"(in_ch={in_ch}, use_gnn={use_gnn}, gnn_layers={gnn_layers})"
    )

    model = PatchTransformer(
        in_ch=in_ch,
        dim=128,
        depth=3,
        heads=4,
        k=PATCH_SIZE,
        dropout=0.1,
        use_gnn=use_gnn,
        gnn_layers=gnn_layers,
        gnn_eight_neighbors=True,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    pos_weight = torch.tensor([pos_weight_val], device=DEVICE)
    criterion = BCEDiceLoss(
        pos_weight=pos_weight,
        bce_weight=1.0,
        dice_weight=1.0,
    )

    # Tùy version torchmetrics:
    # - Nếu dùng bản mới: BinaryAUROC(task="binary")
    # - Nếu bản cũ: BinaryAUROC()
    try:
        metric_auc = BinaryAUROC(task="binary").to(DEVICE)
    except TypeError:
        metric_auc = BinaryAUROC().to(DEVICE)

    return model, optimizer, criterion, metric_auc


def build_ft_model_for_inference(
    in_ch: Optional[int] = None,
    use_gnn: bool = True,
    gnn_layers: int = 2,
) -> PatchTransformer:
    """
    Tạo model Ft với cấu hình đúng dùng cho inference / CA.

    Args
    ----
    in_ch : Optional[int]
        Số kênh input. Nếu None -> dùng N_BANDS - 1
        (giả định đã bỏ band Active fire khỏi input Ft).
    use_gnn : bool
        Có dùng Grid-GNN trước Transformer hay không (nên để True cho đồng nhất với train).
    gnn_layers : int
        Số block GNN (message passing) trên lưới K×K.

    Ghi chú:
    - Khi load checkpoint, số layer GNN / dim / heads / k / in_ch phải
      khớp với cấu hình lúc train.
    """
    if in_ch is None:
        in_ch = N_BANDS - 1

    model = PatchTransformer(
        in_ch=in_ch,
        dim=128,
        depth=3,
        heads=4,
        k=PATCH_SIZE,
        dropout=0.3,  # inference có thể để 0 cho ổn định
        use_gnn=use_gnn,
        gnn_layers=gnn_layers,
        gnn_eight_neighbors=True,
    )
    return model
