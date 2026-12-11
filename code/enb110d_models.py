from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int = 12*110, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x.flatten(1))


class CNN1DEncoder(nn.Module):
    def __init__(self, input_dim: int = 110, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(128, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
    def forward(self, x):
        # input [B,T,F] -> [B,F,T]
        return self.proj(self.conv(x.transpose(1,2)))


class GRUEncoder(nn.Module):
    def __init__(self, input_dim: int = 110, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
    def forward(self, x):
        _, h = self.gru(x)
        return self.proj(h[-1])


class Classifier(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_dim: int = 128):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_dim, 2)
    def forward(self, x):
        z = self.encoder(x)
        return self.head(z), z


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradientReversal.apply(x, lambd)


class DomainHead(nn.Module):
    def __init__(self, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )
    def forward(self, z):
        return self.net(z)


def coral_loss(zs: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
    if zs.size(0) < 2 or zt.size(0) < 2:
        return torch.zeros((), device=zs.device)
    d = zs.size(1)
    zs = zs - zs.mean(0, keepdim=True)
    zt = zt - zt.mean(0, keepdim=True)
    cs = zs.t().matmul(zs) / max(zs.size(0)-1, 1)
    ct = zt.t().matmul(zt) / max(zt.size(0)-1, 1)
    return ((cs-ct)**2).mean() / (4*d*d)


def _gaussian_kernel(x: torch.Tensor, y: torch.Tensor, kernel_mul=2.0, kernel_num=5):
    total = torch.cat([x,y], dim=0)
    dist2 = torch.cdist(total, total, p=2.0).pow(2)
    n = total.size(0)
    bw = dist2.detach().sum() / max(n*n-n,1)
    bw = torch.clamp(bw, min=1e-6) / (kernel_mul ** (kernel_num//2))
    kernels = sum(torch.exp(-dist2 / (bw*(kernel_mul**i))) for i in range(kernel_num))
    return kernels


def mmd_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.size(0) < 2 or y.size(0) < 2:
        return torch.zeros((), device=x.device)
    K = _gaussian_kernel(x,y)
    nx = x.size(0)
    xx = K[:nx,:nx]
    yy = K[nx:,nx:]
    xy = K[:nx,nx:]
    return xx.mean() + yy.mean() - 2*xy.mean()


def class_conditional_alignment(zs, ys, zt, target_logits, confidence=0.8, margin=1.0):
    """CAN-inspired class-conditional alignment, not an exact reproduction of published CAN.
    Uses only source labels and high-confidence target pseudo-labels.
    """
    pt = torch.softmax(target_logits.detach(), dim=1)
    conf, yt = pt.max(1)
    mask = conf >= confidence
    if mask.sum() < 2:
        return torch.zeros((), device=zs.device)
    zt2 = zt[mask]
    yt2 = yt[mask]
    losses = []
    src_proto = []
    tgt_proto = []
    for c in [0,1]:
        ms = ys == c
        mt = yt2 == c
        if ms.sum() > 0 and mt.sum() > 0:
            ps = zs[ms].mean(0)
            ptc = zt2[mt].mean(0)
            losses.append(F.mse_loss(ps, ptc))
            src_proto.append(ps)
            tgt_proto.append(ptc)
    if not losses:
        return torch.zeros((), device=zs.device)
    loss = torch.stack(losses).mean()
    if len(src_proto) == 2:
        sep_s = torch.norm(src_proto[0]-src_proto[1], p=2)
        sep_t = torch.norm(tgt_proto[0]-tgt_proto[1], p=2)
        loss = loss + 0.1*F.relu(margin-sep_s) + 0.1*F.relu(margin-sep_t)
    return loss


class CorrelationGCNEncoder(nn.Module):
    """Topology-aware supplementary baseline.
    Nodes are 110 features; each node has the 12 time steps as attributes.
    Adjacency is fixed and built from source-training correlations only.
    This is deliberately named CorrGCN, not the published TCDF-GCN method.
    """
    def __init__(self, adjacency: torch.Tensor, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("A", adjacency)
        self.lin1 = nn.Linear(12, 64)
        self.lin2 = nn.Linear(64, hidden_dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        # x [B,T,F] -> nodes [B,F,T]
        h = x.transpose(1,2)
        h = torch.einsum('ij,bjk->bik', self.A, h)
        h = F.relu(self.lin1(h))
        h = torch.einsum('ij,bjk->bik', self.A, h)
        h = F.relu(self.lin2(h))
        h = self.drop(h)
        return h.mean(1)


def build_encoder(name: str, input_dim: int, hidden_dim: int, dropout: float, adjacency: Optional[torch.Tensor]=None):
    name = name.lower()
    if name == "mlp":
        return MLPEncoder(12*input_dim, hidden_dim, dropout)
    if name == "cnn1d":
        return CNN1DEncoder(input_dim, hidden_dim, dropout)
    if name == "gru":
        return GRUEncoder(input_dim, hidden_dim, dropout)
    if name == "corrgcn":
        if adjacency is None:
            raise ValueError("adjacency required for CorrGCN")
        return CorrelationGCNEncoder(adjacency, hidden_dim, dropout)
    raise ValueError(name)
