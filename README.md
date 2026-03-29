# Neural Field Models for Airfoil Pressure Prediction
## Complete Code Package

### Project Summary

Neural field models for predicting pressure fields around airfoils using CFD data.
Best result: **V6 Pressure-Only** achieving **41.7 Pa MAE** and **R²=0.92**.

---

### Model Evolution

| Version | MAE (Pa) | R² | Status | Key Feature |
|---------|----------|----|--------|-------------|
| Baseline | 167 | - | ✓ | Starting point |
| V3 | 189 | - | ✗ | Severe overfitting |
| V4 | 278 | - | ✗ | Catastrophic failure (coord noise) |
| V5 | 80.4 | 0.81 | ✓ | Multi-output (pressure + velocity) |
| **V6** | **41.7** | **0.92** | **✓ BEST** | **Pressure-only, 48% improvement** |
| V7 | TBD | TBD | In progress | FiLM conditioning, Cp prediction |
| V8 SOTA | -0.09 | -0.09 | ✗ FAILED | H-SIREN + Hypernetwork (too complex) |
| V8 Safe | TBD | TBD | Recommended | V6 architecture + minimal improvements |
| V8 Lite | TBD | TBD | Experimental | SIREN + FiLM (requires tuning) |

---

### File Structure

```
neural_field_package/
├── README.md                           ← This file
├── docs/
│   └── Research_Roadmap.md             ← Comprehensive research & architecture guide
├── V6/
│   └── V6_PRESSURE_COMPLETE.py         ← Best model (41.7 Pa, R²=0.92)
├── V7/
│   ├── V7_DOWNLOAD_DATA.py             ← Data download script (run first)
│   └── V7_NEXT_GEN.py                  ← V7 with FiLM, Cp, GMSE, stratified sampling
└── V8/
    ├── V8_SOTA.py                      ← REFERENCE ONLY (failed model)
    ├── V8_SAFE.py                      ← Proven V6 arch + deeper + ensemble
    └── V8_LITE.py                      ← Experimental SIREN + FiLM
```

---

### How to Run

#### V6 (Recommended starting point)
```bash
# In Google Colab with GPU runtime:
%run V6_PRESSURE_COMPLETE.py
# Auto-downloads data, trains, evaluates, generates plots
```

#### V7 (Next generation)
```bash
# Step 1: Download data
%run V7_DOWNLOAD_DATA.py

# Step 2: Train
%run V7_NEXT_GEN.py
```

#### V8 Safe (If V7 doesn't improve)
```bash
# Uses proven V6 architecture with ensemble
%run V8_SAFE.py
```

---

### Data

- **51 valid CFD cases** (39 train / 5 val / 7 test)
- **3 domains per case**: airfoil, plane, sym
- **Columns**: x-coordinate, y-coordinate, z-coordinate, total-pressure
- **Pressure range**: [-3262.6, 2664.0] Pa
- Auto-downloaded from Google Drive

---

### Architecture (V6 - Best)

- **MultiscaleFourierEncoder**: 6 frequency bands [1, 2, 5, 10, 20, 40]
- **ResidualBlocks**: GELU activation + LayerNorm, 0.1 residual scale
- **256 hidden dim**, 8 layers, **~4.7M parameters**
- **Curriculum learning**: Peak weight 1→15 over 500 epochs
- **AdamW** + CosineAnnealingWarmRestarts
- **600 epochs** with patience 100

---

### Key Lessons Learned

1. **Simpler is better**: V6 (pressure-only, GELU) >> V8 SOTA (H-SIREN, hypernetwork)
2. **Don't filter data**: Curriculum AoA filtering removed too many training cases
3. **SIREN needs care**: Requires specific initialization, normalization, and LR tuning
4. **Peak weights matter**: Curriculum learning for suction peaks is critical
5. **Coord noise is dangerous**: V4 failure from coordinate augmentation

---

### Publication Roadmap (from Research Doc)

**Phase 1** (1-2 weeks): Fourier encoding, region-weighted loss, gradient loss → 10-20% MAE reduction
**Phase 2** (2-4 weeks): SIREN, multi-scale encoding, attention → 20-40% MAE reduction  
**Phase 3** (4-6 weeks): Physics-informed constraints, SDF enforcement
**Phase 4** (6-8 weeks): Ensemble UQ, Cl/Cd validation, AirfRANS benchmark
**Phase 5** (8-12 weeks): Geometry generalization, meta-learning

**Target**: R² > 0.97, relative error < 2%, suitable for AIAA Journal / JCP publication
