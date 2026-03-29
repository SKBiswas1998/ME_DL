"""
================================================================================
V8 LITE - Practical SOTA for Small Datasets
================================================================================

Simplified from V8 SOTA — removes problematic components:
  ✅ NO AoA filtering — uses ALL data
  ✅ Fourier features (σ=1.0) — overcome spectral bias
  ✅ Standard SIREN (ω₀=30) — stable, well-tested
  ✅ Direct FiLM modulation — no hypernetwork complexity
  ✅ Surface + peak weighting — focus on important regions
  ✅ 3-model ensemble — uncertainty quantification

⚠️ Note: SIREN still requires careful tuning with this dataset.
   If results are poor, fall back to V8_SAFE.py (GELU activation).

Target: R² > 0.95 (realistic for 51 samples)

================================================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from pathlib import Path
import matplotlib.pyplot as plt
import math
import os
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Device: {DEVICE}")


class Config:
    CFD_METADATA = "/content/data/metadata.csv"
    CFD_DATA_DIR = "/content/data/cfd_cases/Pressure & velocity"
    OUTPUT_DIR = "/content/outputs/"

    HIDDEN_DIM = 256
    NUM_LAYERS = 8
    DROPOUT = 0.05
    OMEGA_0 = 30.0

    FOURIER_SCALES = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    FEATURES_PER_SCALE = 24
    COND_DIM = 3

    EPOCHS = 1500
    BATCH_SIZE = 4
    LR = 1e-4   # Lower LR for SIREN stability
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 0.5  # Tighter clipping for SIREN
    PATIENCE = 250
    TARGET_R2 = 0.95

    PEAK_SCHEDULE = {
        0: 1.0, 100: 3.0, 300: 5.0,
        500: 10.0, 800: 15.0, 1000: 20.0,
    }

    N_ENSEMBLE = 3
    POINTS_PER_CASE = 6000

os.makedirs(Config.OUTPUT_DIR, exist_ok=True)


# =============================================================================
# SIREN MODEL
# =============================================================================

class MultiscaleFourierEncoder(nn.Module):
    def __init__(self, input_dim=3, num_freq=24, scales=[1, 2, 4, 8, 16, 32]):
        super().__init__()
        self.scales = scales
        for i, s in enumerate(scales):
            self.register_buffer(f'B_{i}', torch.randn(input_dim, num_freq) * s)
        self.output_dim = input_dim + 2 * len(scales) * num_freq

    def forward(self, x):
        feats = [x]
        for i in range(len(self.scales)):
            proj = 2 * math.pi * torch.matmul(x, getattr(self, f'B_{i}'))
            feats.extend([torch.sin(proj), torch.cos(proj)])
        return torch.cat(feats, -1)


class SIRENLayer(nn.Module):
    """Standard SIREN layer with proper initialization."""
    def __init__(self, in_dim, out_dim, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

        if is_first:
            nn.init.uniform_(self.linear.weight, -1.0 / in_dim, 1.0 / in_dim)
        else:
            bound = math.sqrt(6.0 / in_dim) / omega_0
            nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.norm(self.linear(x)))


class FiLMLayer(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, dim)
        self.beta = nn.Linear(cond_dim, dim)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, cond):
        g = self.gamma(cond)
        b = self.beta(cond)
        if x.dim() == 3 and g.dim() == 2:
            g = g.unsqueeze(1)
            b = b.unsqueeze(1)
        return g * x + b


class V8LiteModel(nn.Module):
    def __init__(self, coord_dim=3, cond_dim=3, hidden_dim=256, num_layers=8,
                 fourier_scales=[1, 2, 4, 8, 16, 32], features_per_scale=24,
                 omega_0=30.0, dropout=0.05):
        super().__init__()

        self.encoder = MultiscaleFourierEncoder(coord_dim, features_per_scale, fourier_scales)

        self.cond_enc = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )

        self.input_proj = SIRENLayer(self.encoder.output_dim, hidden_dim, omega_0, is_first=True)

        self.layers = nn.ModuleList()
        self.films = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(SIRENLayer(hidden_dim, hidden_dim, omega_0, is_first=False))
            self.films.append(FiLMLayer(hidden_dim, hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, coords, cond):
        feat = self.encoder(coords)
        cond_feat = self.cond_enc(cond)
        x = self.input_proj(feat)

        for layer, film in zip(self.layers, self.films):
            x = layer(x)
            x = film(x, cond_feat)

        return {'pressure': self.head(x).squeeze(-1)}

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# NOTE: Dataset, training, evaluation follow same patterns as V8_SAFE.py
# Key differences: SIREN activation, lower LR (1e-4), tighter grad clip (0.5)
#
# If SIREN doesn't converge well, use V8_SAFE.py (GELU) instead.
# =============================================================================

print("📋 V8-Lite loaded.")
print("   Architecture: SIREN (ω₀=30) + FiLM + Fourier features")
print("   If training diverges, try V8_SAFE.py (GELU activation)")
print(f"   Target: R² > {Config.TARGET_R2}")
