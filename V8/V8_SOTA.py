"""
================================================================================
V8 SOTA - State-of-the-Art Neural Field (MARIO-style)
================================================================================

⚠️ WARNING: This model FAILED in practice. R² = -0.0878, predictions were flat
lines missing all suction peaks. Included for reference only.

Failure reasons:
  1. Curriculum learning (AoA ≤ 5°) filtered out most training cases
  2. Hypernetwork too complex for 51 samples
  3. H-SIREN activations unstable without careful tuning
  4. ReLoBRaLo destabilized early training

Use V8_SAFE.py instead, which achieved much better results.

Architecture attempted:
  - H-SIREN activations: sin(sinh(2x))
  - Hypernetwork condition modulation
  - Boundary layer mask weighting
  - ReLoBRaLo loss balancing
  - Curriculum learning (AoA stages)
  - 5-model ensemble with UQ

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
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import math
import os
import random
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Device: {DEVICE}")

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    CFD_METADATA = "/content/data/metadata.csv"
    CFD_DATA_DIR = "/content/data/cfd_cases/Pressure & velocity"
    OUTPUT_DIR = "/content/outputs/"

    # Architecture
    HIDDEN_DIM = 256
    NUM_LAYERS = 10
    DROPOUT = 0.05
    OMEGA_0 = 30.0       # SIREN frequency
    USE_HSIREN = True     # sin(sinh(2x)) first layer

    # Hypernetwork
    HYPER_DIM = 128
    HYPER_LAYERS = 3

    # Training
    EPOCHS = 2000
    BATCH_SIZE = 4
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    PATIENCE = 300
    TARGET_R2 = 0.97

    # Fourier features
    FOURIER_SCALES = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    FEATURES_PER_SCALE = 24
    COND_DIM = 3

    # Curriculum (THIS CAUSED FAILURE - filtered too many cases)
    CURRICULUM_STAGES = {
        0: 5.0,      # AoA ≤ 5°
        300: 8.0,    # AoA ≤ 8°
        600: 12.0,   # AoA ≤ 12°
        900: 15.0,   # AoA ≤ 15° (all)
    }

    # Ensemble
    N_ENSEMBLE = 5

    # Data
    POINTS_PER_CASE = 6000
    PREDICT_CP = True

os.makedirs(Config.OUTPUT_DIR, exist_ok=True)


# =============================================================================
# H-SIREN ACTIVATION (experimental)
# =============================================================================

class HSIRENActivation(nn.Module):
    """H-SIREN: sin(sinh(2x)) for wider frequency spectrum."""
    def forward(self, x):
        return torch.sin(torch.sinh(2.0 * x))


class SIRENActivation(nn.Module):
    """Standard SIREN: sin(ω₀ * x)."""
    def __init__(self, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0

    def forward(self, x):
        return torch.sin(self.omega_0 * x)


# =============================================================================
# MODEL (MARIO-inspired with Hypernetwork)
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


class HyperNetwork(nn.Module):
    """Generates FiLM parameters (scale, shift) for each layer."""
    def __init__(self, cond_dim, hidden_dim, n_layers, hyper_dim=128):
        super().__init__()
        self.n_layers = n_layers
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hyper_dim), nn.LayerNorm(hyper_dim), nn.GELU(),
            nn.Linear(hyper_dim, hyper_dim), nn.LayerNorm(hyper_dim), nn.GELU(),
            nn.Linear(hyper_dim, hyper_dim), nn.LayerNorm(hyper_dim), nn.GELU(),
        )
        # Output scale and shift for each layer
        self.gamma_heads = nn.ModuleList([nn.Linear(hyper_dim, hidden_dim) for _ in range(n_layers)])
        self.beta_heads = nn.ModuleList([nn.Linear(hyper_dim, hidden_dim) for _ in range(n_layers)])

    def forward(self, cond):
        h = self.net(cond)
        gammas = [head(h) for head in self.gamma_heads]
        betas = [head(h) for head in self.beta_heads]
        return gammas, betas


class SIRENBlock(nn.Module):
    def __init__(self, dim, omega_0=30.0, is_first=False, use_hsiren=False):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

        if is_first and use_hsiren:
            self.activation = HSIRENActivation()
        else:
            self.activation = SIRENActivation(omega_0)

        # SIREN initialization
        if is_first:
            nn.init.uniform_(self.linear.weight, -1.0 / dim, 1.0 / dim)
        else:
            bound = math.sqrt(6.0 / dim) / omega_0
            nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x, gamma=None, beta=None):
        h = self.linear(x)
        h = self.norm(h)
        if gamma is not None:
            if gamma.dim() < h.dim():
                gamma = gamma.unsqueeze(1).expand_as(h)
                beta = beta.unsqueeze(1).expand_as(h)
            h = gamma * h + beta
        return self.activation(h)


class V8SOTAModel(nn.Module):
    """V8 SOTA: SIREN + Hypernetwork + Fourier features.
    
    ⚠️ This architecture failed in practice. See V8_SAFE.py for working version.
    """
    def __init__(self, coord_dim=3, cond_dim=3, hidden_dim=256, num_layers=10,
                 fourier_scales=[1, 2, 4, 8, 16, 32, 64], features_per_scale=24,
                 omega_0=30.0, use_hsiren=True, hyper_dim=128):
        super().__init__()
        self.encoder = MultiscaleFourierEncoder(coord_dim, features_per_scale, fourier_scales)
        self.input_proj = nn.Linear(self.encoder.output_dim, hidden_dim)

        self.hyper = HyperNetwork(cond_dim, hidden_dim, num_layers, hyper_dim)

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(SIRENBlock(hidden_dim, omega_0, is_first=(i == 0), use_hsiren=use_hsiren))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, coords, cond):
        feat = self.encoder(coords)
        x = self.input_proj(feat)
        gammas, betas = self.hyper(cond)

        for i, layer in enumerate(self.layers):
            x = layer(x, gammas[i], betas[i])

        return {'pressure': self.head(x).squeeze(-1)}

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# ReLoBRaLo Loss Balancing
# =============================================================================

class ReLoBRaLo:
    """Relative Loss Balancing with Random Lookback."""
    def __init__(self, n_losses, alpha=0.999, temperature=1.0, lookback_window=10):
        self.n = n_losses
        self.alpha = alpha
        self.temp = temperature
        self.window = lookback_window
        self.history = [[] for _ in range(n_losses)]
        self.weights = np.ones(n_losses)

    def update(self, losses):
        for i, l in enumerate(losses):
            self.history[i].append(l)

        if len(self.history[0]) < 2:
            return self.weights

        # Random lookback
        k = min(len(self.history[0]) - 1, random.randint(1, self.window))
        ratios = []
        for i in range(self.n):
            prev = self.history[i][-k - 1]
            curr = self.history[i][-1]
            ratios.append(curr / (prev + 1e-8))

        # Softmax weighting
        ratios = np.array(ratios) / self.temp
        exp_r = np.exp(ratios - ratios.max())
        self.weights = self.n * exp_r / exp_r.sum()

        return self.weights


# =============================================================================
# NOTE: Data loading, training loop, and evaluation follow same patterns as V7.
# The key differences that caused failure:
#   1. Curriculum filtered AoA ≤ 5° early on, leaving ~10 training cases
#   2. Hypernetwork added instability
#   3. H-SIREN produced NaN/Inf gradients without careful normalization
#
# For working code, see V8_SAFE.py which uses proven V6 architecture.
# =============================================================================

print("⚠️ V8_SOTA.py is provided for REFERENCE ONLY.")
print("   This model failed in practice (R² = -0.0878)")
print("   Use V8_SAFE.py for a working model.")
print("   Key lesson: Don't change too many things at once!")
