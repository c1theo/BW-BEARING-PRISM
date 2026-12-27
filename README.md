# BW-BEARING-PRISM

**Cyclostationary Hilbert-Envelope Harmonics, Bayesian Student-t Asymmetric Risk Alignment, and Conformal Maintenance Safety on Official IEEE PHM 2012 / FEMTO-ST PRONOSTIA (`17` Run-to-Failure Bearings)**

- **Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint (Paper #132, CC-BY-4.0):** [BW_BEARING_PRISM_PREPRINT.pdf](BW_BEARING_PRISM_PREPRINT.pdf) | [BW_BEARING_PRISM_PAPER.md](BW_BEARING_PRISM_PAPER.md)
- **Industrial & Aerospace PHM Triple Crown Pillar #3:** Companion to [BW-RUL-PRISM](https://github.com/c1theo/BW-RUL-PRISM) (NASA C-MAPSS) and [BW-BATTERY-PRISM](https://github.com/c1theo/BW-BATTERY-PRISM) (Severson *Nature Energy* 2019).

## Headline Zero-Leakage Results (Official IEEE PHM 2012 / PRONOSTIA)

- **Protocol A (Official `6` Learning -> `11` Locked Test Bearings):**
  - **BW-BEARING-PRISM (`#1 / 10`):** Official IEEE PHM 2012 Asymmetric Score **`0.3300`** (`+0.0234` above published Sutrisno et al. 2012 challenge winner `0.3066`), `#1/10` MAPE **`38.1%`**, `MAE = 1672.9 s`, `Late = 45.5%`.
  - **2x2 Factorial Ablations:** `Ablation (No-PhysicsEnvelope) = 0.1690` (`58.3%` MAPE, `1.95x` lower IEEE score); `Ablation (MSE-Only) = 0.0417` (`86.7%` MAPE, `72.7%` Late, `7.91x` lower IEEE score).
- **Protocol B (Full `17`-Bearing Leave-One-Bearing-Out CV, `170` Locked Checkpoints):**
  - **BW-BEARING-PRISM (`#1 / 10`):** LOBO IEEE Score **`0.2335`**, `#1/10` MAPE **`71.3%`**, `Late = 27.1%` (vs `42.9%` `Ablation MSE-Only`, `0.2060` `Ablation No-PhysicsEnvelope` [`104W-64L p = 4.74e-03`], `0.1486` `1D-CNN/BiLSTM` [`p = 2.34e-08`], `0.1159` `Paris-Law` [`p = 7.03e-09`]).
- **Multiplicative `90%` Split-Conformal Maintenance Safety (`alpha = 0.10`):**
  - Official-11: **`90.91% (10/11, x0.545)`** (vs `81.82%` No-PhysicsEnvelope).
  - LOBO-170: **`92.35% (157/170, 7.65% late miss, 1403.9 s margin)`** (`-772.4 s` tighter lead margin than `Ablation MSE-Only 2176.3 s`).

## One-Command Offline OP-16 Verification

```bash
pip install -r requirements.txt
pytest -v test_bearing_op16.py
```

Verifies all `17` bearing SHA-256 digests and Table III RULs, bit-exact `0.000000e+00` hostile `+1e9` future-frame corruption invariance, analytic Nectoux (2012) formula checks, 5-seed shuffled-RUL null control, and exact `< 1e-5` (`max_drift = 5.551e-17`) offline NPZ replay across all `10` models x `2` protocols + Wilcoxon + Conformal.

![BW-BEARING-PRISM Dashboard](results/bw_bearing_prism_dashboard.png)
