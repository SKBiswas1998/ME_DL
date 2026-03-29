"""
V6 Pipeline Smoke Test - Verifies data loading, model forward pass, and training loop.
Runs 10 epochs on CPU with reduced points to validate everything works.
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

# ─── Paths (local) ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CFD_DATA_DIR = DATA_DIR / "cfd_cases" / "Pressure & velocity"
METADATA_PATH = DATA_DIR / "metadata.csv"
OUTPUT_DIR = BASE_DIR / "smoke_test_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Generate metadata.csv if missing ────────────────────────────────────────

def generate_metadata():
    """Create a metadata.csv from the case folders with placeholder conditions.

    NOTE: Re, b/c, AoA_deg are DUMMY values for pipeline testing only.
    Real training requires the actual metadata from Google Drive.
    """
    if METADATA_PATH.exists():
        print(f"  Metadata exists: {METADATA_PATH}")
        return

    case_ids = sorted(set(
        int(f.rsplit(' ', 1)[0])
        for f in os.listdir(CFD_DATA_DIR)
        if ' ' in f and not f.startswith('.')
    ))

    # Dummy conditions — pipeline test only
    np.random.seed(42)
    df = pd.DataFrame({
        'CaseID': case_ids,
        'Re': np.random.uniform(2e6, 6e6, len(case_ids)),
        'b/c': np.random.uniform(0.1, 0.3, len(case_ids)),
        'AoA_deg': np.random.uniform(-5, 15, len(case_ids)),
    })
    df.to_csv(METADATA_PATH, index=False)
    print(f"  Generated dummy metadata for {len(case_ids)} cases")
    print(f"  WARNING: Using placeholder flow conditions — not for real training!")


# ─── Copy model/dataset/training code from V6 ────────────────────────────────
# (Identical to V6_PRESSURE_COMPLETE.py, with reduced config)

class Config:
    HIDDEN_DIM = 128          # Reduced from 256
    NUM_LAYERS = 4            # Reduced from 8
    DROPOUT = 0.1
    FOURIER_SCALES = [1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
    FEATURES_PER_SCALE = 24
    NUM_EPOCHS = 10           # Reduced from 600
    BATCH_SIZE = 4
    LR = 3e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    PATIENCE = 100
    POINTS_PER_DOMAIN = 1000  # Reduced from 5000
    PEAK_SCHEDULE = {0: 1.0, 5: 3.0}


class MultiscaleFourierEncoder(nn.Module):
    def __init__(self, input_dim=3, num_freq_per_scale=24,
                 scales=[1.0, 2.0, 5.0, 10.0, 20.0, 40.0]):
        super().__init__()
        self.scales = scales
        self.num_freq_per_scale = num_freq_per_scale
        for i, scale in enumerate(scales):
            B = torch.randn(input_dim, num_freq_per_scale) * scale
            self.register_buffer(f'B_{i}', B)
        self.output_dim = input_dim + 2 * len(scales) * num_freq_per_scale

    def forward(self, x):
        features = [x]
        for i in range(len(self.scales)):
            B = getattr(self, f'B_{i}')
            proj = 2 * math.pi * torch.matmul(x, B)
            features.append(torch.sin(proj))
            features.append(torch.cos(proj))
        return torch.cat(features, dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1, scale=0.1):
        super().__init__()
        self.scale = scale
        self.block = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.LayerNorm(dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x):
        return x + self.scale * self.block(x)


class PressureNeuralFieldV6(nn.Module):
    def __init__(self, coord_dim=3, cond_dim=3, hidden_dim=128, num_layers=4,
                 fourier_scales=[1.0, 2.0, 5.0, 10.0, 20.0, 40.0],
                 features_per_scale=24, dropout=0.1):
        super().__init__()
        self.coord_encoder = MultiscaleFourierEncoder(coord_dim, features_per_scale, fourier_scales)
        coord_feat_dim = self.coord_encoder.output_dim

        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
        )

        total_input = coord_feat_dim + hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(total_input, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.skip_proj = nn.Sequential(
            nn.Linear(total_input, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout, scale=0.1) for _ in range(num_layers)
        ])
        self.pressure_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, coords, cond):
        B, N, _ = coords.shape
        coord_feat = self.coord_encoder(coords)
        cond_feat = self.cond_encoder(cond).unsqueeze(1).expand(-1, N, -1)
        x_input = torch.cat([coord_feat, cond_feat], dim=-1)
        x = self.input_proj(x_input)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == len(self.layers) // 2:
                x = x + 0.1 * self.skip_proj(x_input)
        pressure = self.pressure_head(x).squeeze(-1)
        return {'pressure': pressure}

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_case_data(case_id, data_dir):
    data_dir = Path(data_dir)
    all_coords, all_pressure = [], []
    for domain in ['airfoil', 'plane', 'sym']:
        for fmt in [f"{int(case_id)} {domain}", f"{int(case_id)}_{domain}",
                    f"{int(case_id)}{domain}"]:
            path = data_dir / fmt
            if path.exists():
                try:
                    if path.is_dir():
                        for csv_file in path.glob('*.csv'):
                            df = pd.read_csv(csv_file)
                            df.columns = df.columns.str.strip()
                            coords = np.column_stack([
                                df['x-coordinate'].values,
                                df['y-coordinate'].values,
                                df['z-coordinate'].values,
                            ])
                            pressure = df['total-pressure'].values
                            all_coords.append(coords)
                            all_pressure.append(pressure)
                    else:
                        df = pd.read_csv(path)
                        df.columns = df.columns.str.strip()
                        coords = np.column_stack([
                            df['x-coordinate'].values,
                            df['y-coordinate'].values,
                            df['z-coordinate'].values,
                        ])
                        pressure = df['total-pressure'].values
                        all_coords.append(coords)
                        all_pressure.append(pressure)
                    break
                except Exception as e:
                    continue
    if not all_coords:
        return None, None
    return np.vstack(all_coords), np.concatenate(all_pressure)


class PressureDatasetV6(Dataset):
    def __init__(self, metadata_path, data_dir, case_ids=None,
                 points_per_domain=1000, stats=None, augment=False):
        self.data_dir = Path(data_dir)
        self.points_per_domain = points_per_domain

        self.metadata = pd.read_csv(metadata_path)
        self.metadata.columns = self.metadata.columns.str.strip()

        self.cond_cols = []
        for col in ['Re', 'Reynolds', 'b/c', 'AoA_deg', 'AoA', 'Mach']:
            if col in self.metadata.columns:
                self.cond_cols.append(col)

        if case_ids is not None:
            self.metadata = self.metadata[
                self.metadata['CaseID'].isin(case_ids)
            ].copy()

        valid_cases = []
        for _, row in self.metadata.iterrows():
            coords, pressure = load_case_data(row['CaseID'], data_dir)
            if coords is not None:
                valid_cases.append(row['CaseID'])
            else:
                print(f"    WARN: Case {row['CaseID']} failed to load")

        self.metadata = self.metadata[
            self.metadata['CaseID'].isin(valid_cases)
        ].reset_index(drop=True)

        if stats is None:
            self.stats = self._compute_stats()
        else:
            self.stats = stats

        print(f"   {len(self.metadata)} valid cases loaded")

    def _compute_stats(self):
        all_coords, all_pressure = [], []
        for _, row in self.metadata.iterrows():
            coords, pressure = load_case_data(row['CaseID'], self.data_dir)
            if coords is not None:
                all_coords.append(coords)
                all_pressure.append(pressure)
        all_coords = np.vstack(all_coords)
        all_pressure = np.concatenate(all_pressure)
        cond_values = self.metadata[self.cond_cols].values.astype(np.float32)
        stats = {
            'coord_mean': all_coords.mean(axis=0),
            'coord_std': all_coords.std(axis=0) + 1e-8,
            'p_mean': all_pressure.mean(),
            'p_std': all_pressure.std() + 1e-8,
            'p_min': all_pressure.min(),
            'p_max': all_pressure.max(),
            'cond_mean': cond_values.mean(axis=0),
            'cond_std': cond_values.std(axis=0) + 1e-8,
        }
        print(f"   Pressure range: [{stats['p_min']:.1f}, {stats['p_max']:.1f}] Pa")
        print(f"   Pressure mean: {stats['p_mean']:.1f}, std: {stats['p_std']:.1f}")
        return stats

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        coords, pressure = load_case_data(row['CaseID'], self.data_dir)
        n_points = len(coords)
        if n_points > self.points_per_domain:
            indices = np.random.choice(n_points, self.points_per_domain, replace=False)
        else:
            indices = np.arange(n_points)
        coords = coords[indices].astype(np.float32)
        pressure = pressure[indices].astype(np.float32)
        coords = (coords - self.stats['coord_mean']) / self.stats['coord_std']
        pressure_norm = (pressure - self.stats['p_mean']) / self.stats['p_std']
        cond = row[self.cond_cols].values.astype(np.float32)
        cond = (cond - self.stats['cond_mean']) / self.stats['cond_std']
        peak_threshold = (self.stats['p_min'] - self.stats['p_mean']) / self.stats['p_std'] * 0.5
        peak_mask = (pressure_norm < peak_threshold).astype(np.float32)
        return {
            'coords': torch.from_numpy(coords),
            'pressure': torch.from_numpy(pressure_norm),
            'pressure_raw': torch.from_numpy(pressure),
            'cond': torch.from_numpy(cond),
            'peak_mask': torch.from_numpy(peak_mask),
            'case_id': int(row['CaseID']),
        }


# ─── Loss / collate ──────────────────────────────────────────────────────────

class PressureLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.peak_weight = 1.0

    def set_peak_weight(self, weight):
        self.peak_weight = weight

    def forward(self, pred, target, peak_mask):
        mse = (pred - target) ** 2
        weights = torch.ones_like(mse) + peak_mask * (self.peak_weight - 1.0)
        return (mse * weights).mean()


def collate_fn(batch):
    return {
        'coords': torch.stack([b['coords'] for b in batch]),
        'pressure': torch.stack([b['pressure'] for b in batch]),
        'pressure_raw': torch.stack([b['pressure_raw'] for b in batch]),
        'cond': torch.stack([b['cond'] for b in batch]),
        'peak_mask': torch.stack([b['peak_mask'] for b in batch]),
        'case_id': [b['case_id'] for b in batch],
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("V6 PIPELINE SMOKE TEST (10 epochs, CPU, reduced model)")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Data dir: {CFD_DATA_DIR}")

    # Step 1: Check data exists
    if not CFD_DATA_DIR.exists():
        print(f"ERROR: Data not found at {CFD_DATA_DIR}")
        return

    n_files = len(os.listdir(CFD_DATA_DIR))
    print(f"  Found {n_files} data files")

    # Step 2: Generate metadata
    print("\n[1/5] Metadata")
    generate_metadata()

    # Step 3: Load data
    print("\n[2/5] Loading data...")
    full_dataset = PressureDatasetV6(
        str(METADATA_PATH), str(CFD_DATA_DIR),
        points_per_domain=Config.POINTS_PER_DOMAIN,
    )

    all_ids = full_dataset.metadata['CaseID'].values.copy()
    n_total = len(all_ids)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)

    np.random.seed(42)
    np.random.shuffle(all_ids)
    train_ids = all_ids[:n_train]
    val_ids = all_ids[n_train:n_train + n_val]
    test_ids = all_ids[n_train + n_val:]

    print(f"   Split: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test")

    stats = full_dataset.stats

    train_dataset = PressureDatasetV6(str(METADATA_PATH), str(CFD_DATA_DIR),
                                       case_ids=train_ids, stats=stats,
                                       points_per_domain=Config.POINTS_PER_DOMAIN)
    val_dataset = PressureDatasetV6(str(METADATA_PATH), str(CFD_DATA_DIR),
                                     case_ids=val_ids, stats=stats,
                                     points_per_domain=Config.POINTS_PER_DOMAIN)
    test_dataset = PressureDatasetV6(str(METADATA_PATH), str(CFD_DATA_DIR),
                                      case_ids=test_ids, stats=stats,
                                      points_per_domain=Config.POINTS_PER_DOMAIN)

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE,
                               shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE,
                             shuffle=False, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE,
                              shuffle=False, collate_fn=collate_fn, num_workers=0)

    # Step 4: Create model
    print("\n[3/5] Creating model...")
    model = PressureNeuralFieldV6(
        coord_dim=3,
        cond_dim=len(full_dataset.cond_cols),
        hidden_dim=Config.HIDDEN_DIM,
        num_layers=Config.NUM_LAYERS,
        fourier_scales=Config.FOURIER_SCALES,
        features_per_scale=Config.FEATURES_PER_SCALE,
        dropout=Config.DROPOUT,
    ).to(DEVICE)
    print(f"   Parameters: {model.count_params():,}")

    # Step 5: Train (10 epochs)
    print(f"\n[4/5] Training {Config.NUM_EPOCHS} epochs...")
    optimizer = AdamW(model.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)
    loss_fn = PressureLoss()

    for epoch in range(Config.NUM_EPOCHS):
        for threshold_epoch, weight in sorted(Config.PEAK_SCHEDULE.items()):
            if epoch >= threshold_epoch:
                loss_fn.set_peak_weight(weight)

        model.train()
        train_losses = []
        for batch in train_loader:
            coords = batch['coords'].to(DEVICE)
            pressure = batch['pressure'].to(DEVICE)
            cond = batch['cond'].to(DEVICE)
            peak_mask = batch['peak_mask'].to(DEVICE)

            optimizer.zero_grad()
            coords = coords.float()
            cond = cond.float()
            pred = model(coords, cond)
            loss = loss_fn(pred['pressure'], pressure, peak_mask)

            if torch.isnan(loss):
                print(f"  ERROR: NaN loss at epoch {epoch+1}!")
                return

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP)
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        # Validation
        model.eval()
        all_true, all_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                coords = batch['coords'].to(DEVICE).float()
                cond = batch['cond'].to(DEVICE).float()
                pred = model(coords, cond)
                p_pred = pred['pressure'].cpu().numpy() * stats['p_std'] + stats['p_mean']
                p_true = batch['pressure_raw'].numpy()
                all_true.append(p_true.flatten())
                all_pred.append(p_pred.flatten())

        all_true = np.concatenate(all_true)
        all_pred = np.concatenate(all_pred)
        val_mae = np.mean(np.abs(all_true - all_pred))
        ss_res = np.sum((all_true - all_pred) ** 2)
        ss_tot = np.sum((all_true - all_true.mean()) ** 2)
        val_r2 = 1 - ss_res / (ss_tot + 1e-8)

        print(f"  Epoch {epoch+1:2d}/{Config.NUM_EPOCHS} | "
              f"Train loss: {np.mean(train_losses):.4f} | "
              f"Val MAE: {val_mae:.1f} Pa | R2: {val_r2:.4f}")

    # Step 6: Quick test eval
    print(f"\n[5/5] Test evaluation...")
    model.eval()
    all_true, all_pred = [], []
    with torch.no_grad():
        for batch in test_loader:
            coords = batch['coords'].to(DEVICE).float()
            cond = batch['cond'].to(DEVICE).float()
            pred = model(coords, cond)
            p_pred = pred['pressure'].cpu().numpy() * stats['p_std'] + stats['p_mean']
            p_true = batch['pressure_raw'].numpy()
            all_true.append(p_true.flatten())
            all_pred.append(p_pred.flatten())

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    test_mae = np.mean(np.abs(all_true - all_pred))
    ss_res = np.sum((all_true - all_pred) ** 2)
    ss_tot = np.sum((all_true - all_true.mean()) ** 2)
    test_r2 = 1 - ss_res / (ss_tot + 1e-8)

    print(f"\n{'='*60}")
    print(f"SMOKE TEST RESULTS")
    print(f"{'='*60}")
    print(f"  Test MAE:  {test_mae:.1f} Pa")
    print(f"  Test R2:   {test_r2:.4f}")
    print(f"  (These are NOT meaningful — only 10 epochs with dummy conditions)")

    # Save a quick plot
    fig, ax = plt.subplots(figsize=(6, 6))
    n_sample = min(10000, len(all_true))
    idx = np.random.choice(len(all_true), n_sample, replace=False)
    ax.scatter(all_true[idx], all_pred[idx], s=1, alpha=0.3)
    lim = [min(all_true.min(), all_pred.min()), max(all_true.max(), all_pred.max())]
    ax.plot(lim, lim, 'r--')
    ax.set_xlabel('True Pressure (Pa)')
    ax.set_ylabel('Predicted Pressure (Pa)')
    ax.set_title(f'Smoke Test Parity (MAE={test_mae:.1f}, R2={test_r2:.4f})')
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plot_path = OUTPUT_DIR / "smoke_test_parity.png"
    plt.savefig(str(plot_path), dpi=150)
    print(f"  Plot saved: {plot_path}")

    print(f"\nPIPELINE SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
