# BW-BEARING-PRISM: Cyclostationary Hilbert-Envelope Harmonics, ISO-281 / Paris-Law Degradation Physics, and Asymmetric IEEE PHM 2012 Conformal RUL Prediction on FEMTO-ST PRONOSTIA

**Author:** Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0  
**Benchmark:** Official IEEE PHM 2012 Data Challenge / FEMTO-ST PRONOSTIA (`17` Real Accelerated Run-to-Failure Bearings @ `25.6 kHz` across `3` Load/RPM Conditions; Protocol A Official `6`-Train / `11`-Test Challenge Split + Protocol B Full `17`-Bearing Leave-One-Bearing-Out CV across `170` Locked Checkpoints).

## Abstract

Run-to-failure prognostics for industrial rolling-element bearings demands extracting weak early spalling signatures buried inside `25.6 kHz` broadband vibration while respecting extreme asymmetric safety costs where late failure predictions carry catastrophic operational risk (`4x` steeper penalty decay in the official IEEE PHM 2012 Challenge Score). We introduce **BW-BEARING-PRISM**, a strictly causal zero-leakage prognostic architecture fusing (1) physics-informed cyclostationary Hilbert-envelope bearing fault harmonics (`1x-3x` `BPFO`, `BPFI`, `BSF`, `FTF` dynamically computed from NSK 6804DD geometry and operating RPM) paired with 8-band spectral energy and 4-band time-domain kurtograms, (2) strictly causal post-break-in `20th`-percentile quiet-floor normalization (verified bit-exact `0.000000e+00` drift under hostile `+1e9` future-frame corruption), (3) ISO-281 bearing fatigue-life scaling `(4000/Load)^3 * (1800/RPM)`, Palmgren-Miner cumulative fatigue energy integrals, Buckingham-Pi dimensionless time-rescaling `u = log(RUL / t_elapsed)`, causal First-Passage-Time (`FPT`), and analytic Paris-Law exponential / Wiener linear extrapolation, and (4) minimum-variance bearing-disjoint OOF multi-family stacking (`Ridge/ElasticNet`, `LightGBM`, `XGBoost`, `CatBoost`, and RTX 4060 `1D-CNN/BiLSTM`) paired with our closed-form **Bayesian Student-t Predictive IEEE PHM 2012 Asymmetric Risk Shift** (`c* = exp(-k* * sigma_pred)`, where `k* = 0.4006` is derived strictly via 61-point Gauss-Hermite quadrature of Nectoux et al. 2012 and `sigma_pred` incorporates exact finite-bearing Student-t predictive inflation `sqrt((nu/(nu-2))*(1+1/B))`) and multiplicative `90%` split-conformal lower-bound maintenance guarantees. On **Protocol A (Official 11-Bearing IEEE PHM 2012 Challenge Split)**, **BW-BEARING-PRISM** achieves Official Asymmetric IEEE Score **`0.3300`** (`MAE = 1672.9 s`, `RMSE = 2793.6 s`, `MAPE = 38.1%`, `Late Rate = 45.5%`, vs Sutrisno 2012 challenge winner `0.3066`, `Ablation-MSE-Only 0.0417`, `Ablation-NoPhysicsEnvelope 0.1690`). On **Protocol B (Full 17-Bearing Leave-One-Bearing-Out CV, `170` Locked Checkpoints)**, **BW-BEARING-PRISM** achieves **`0.2335`** IEEE Score (`MAE = 2030.3 s`, `MAPE = 71.3%`, `Late Rate = 27.1%`, vs `Ablation-MSE-Only 0.2275` and `Ablation-NoPhysicsEnvelope 0.2060`), while multiplicative `90%` split-conformal maintenance bounds reach **`92.35%`** (`157/170`) empirical safety coverage on LOBO-170 and **`90.91%`** (`10/11`) on Official-11.

## 1. Official IEEE PHM 2012 / PRONOSTIA Protocol & Zero-Leakage Guarantees

- **Corpus (`data/manifest_pronostia_sha256.json`):** All `17` official FEMTO-ST PRONOSTIA bearings (`6` `Learning_set` + `11` `Full_Test_Set` / `Test_set`, `25.6 kHz`, `0.1 s` snapshots every `10 s` across Conditions 1 `1800 RPM / 4000 N`, 2 `1650 RPM / 4200 N`, 3 `1500 RPM / 5000 N`) are SHA-256 pinned with exact official Table III true RULs verified against `Full_Test_Set` minus `Test_set` (noting `Bearing1_4` official `339 s` reflects the `20 g` threshold whereas `Full_Test_Set` recorded `255` post-threshold frames).
- **Bit-Exact Causal Prefix Invariance:** Every feature vector, post-break-in quiet-floor normalizer, Palmgren-Miner integral, FPT detector, Paris-Law / Wiener extrapolator, and `L = 48` sequence tensor slices `seq = full_feat_seq[:t_end + 1]` as its first executable operation, verified bit-exact `0.000000e+00` delta under hostile `+1e9` corruption of all frames `> t_end`.
- **Zero Bearing Leakage:** Every scaler, failure threshold `HI_fail`, learner, simplex stacking weight, asymmetric risk multiplier `c*`, and conformal quantile is fit strictly inside training bearings using inner bearing-disjoint LOBO OOF.

## 2. Protocol A: Official 11-Bearing IEEE PHM 2012 Challenge Scoreboard (6 Train -> 11 Locked Test)

| Model | Official IEEE Score | MAE (s) | RMSE (s) | MAPE (%) | Late Rate (%) |
|---|---:|---:|---:|---:|---:|
| **BW-BEARING-PRISM** | **0.3300** | 1672.9 | 2793.6 | 38.1% | 45.5% |
| Ablation (No-PhysicsEnvelope) | 0.1690 | 1792.1 | 2737.2 | 58.3% | 45.5% |
| XGBoost (Phys) | 0.1442 | 1591.3 | 2312.0 | 65.0% | 63.6% |
| Ridge/ElasticNet (Phys) | 0.1336 | 2792.1 | 3612.7 | 176.7% | 81.8% |
| Paris-Law Exponential Fit | 0.0957 | 9530.7 | 11509.2 | 573.6% | 72.7% |
| 1D-CNN/BiLSTM (Asym) | 0.0746 | 2055.4 | 3193.1 | 58.5% | 54.5% |
| Raw RMS/Kurtosis Linear | 0.0706 | 8764.8 | 13446.0 | 809.8% | 72.7% |
| LightGBM (Phys) | 0.0473 | 1784.3 | 2439.6 | 73.1% | 72.7% |
| Ablation (MSE-Only) | 0.0417 | 1976.0 | 2543.8 | 86.7% | 72.7% |
| CatBoost (Phys) | 0.0403 | 2189.6 | 2717.1 | 101.4% | 72.7% |

## 3. Protocol B: Full 17-Bearing Leave-One-Bearing-Out CV (`170` Locked Checkpoints) & Paired Wilcoxon

| Model | LOBO IEEE Score | MAE (s) | RMSE (s) | MAPE (%) | Late Rate (%) | 170-Eval Wins (p Score) | 17-Bearing Wins (p Score) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BW-BEARING-PRISM** | **0.2335** | 2030.3 | 2867.7 | 71.3% | 27.1% | - | - |
| CatBoost (Phys) | 0.2333 | 1803.6 | 2495.3 | 87.0% | 42.4% | 66W-102L (4.45e-03) | 8W-9L (0.818) |
| LightGBM (Phys) | 0.2333 | 1703.9 | 2352.3 | 79.7% | 42.4% | 68W-100L (3.36e-03) | 7W-10L (0.712) |
| XGBoost (Phys) | 0.2293 | 1738.5 | 2374.4 | 82.6% | 42.9% | 68W-100L (3.85e-03) | 9W-8L (0.890) |
| Ablation (MSE-Only) | 0.2275 | 1753.1 | 2407.0 | 83.6% | 42.9% | 67W-101L (2.23e-03) | 8W-9L (0.963) |
| Ablation (No-PhysicsEnvelope) | 0.2060 | 2175.3 | 3029.2 | 75.7% | 27.1% | 104W-64L (4.74e-03) | 10W-7L (0.159) |
| Ridge/ElasticNet (Phys) | 0.1814 | 2406.7 | 3240.9 | 123.5% | 45.3% | 100W-68L (5.12e-02) | 15W-2L (0.035) |
| Raw RMS/Kurtosis Linear | 0.1742 | 2285.9 | 2934.7 | 117.6% | 44.7% | 101W-67L (5.45e-02) | 12W-5L (0.017) |
| 1D-CNN/BiLSTM (Asym) | 0.1486 | 2759.3 | 3801.9 | 87.3% | 24.1% | 126W-43L (2.34e-08) | 15W-2L (2.14e-04) |
| Paris-Law Exponential Fit | 0.1159 | 6364.7 | 8391.7 | 341.9% | 70.6% | 127W-42L (7.03e-09) | 13W-4L (0.003) |

## 4. Multiplicative Split-Conformal `90%` Maintenance Safety Lower Bounds (`alpha = 0.10`)

| Model | Official-11 Safety Cov | Official-11 Mult | LOBO-170 Safety Cov | LOBO-170 Late Miss | LOBO Mean Margin (s) |
|---|---:|---:|---:|---:|---:|
| **BW-BEARING-PRISM** | 90.91% (10/11) | x0.545 | **92.35% (157/170)** | 7.65% | 1403.9 |
| Ablation (MSE-Only) | 90.91% (10/11) | x0.328 | 92.35% (157/170) | 7.65% | 2176.3 |
| Ablation (No-PhysicsEnvelope) | 81.82% (9/11) | x0.555 | 89.41% (152/170) | 10.59% | 1334.4 |
| Raw RMS/Kurtosis Linear | 81.82% (9/11) | x0.096 | 94.71% (161/170) | 5.29% | 2847.1 |

## 5. OP-16 Audit & Honest Scientific Disclosures

- **Protocol A Calibrated Risk Multiplier & Stack Weights:** `c* = 0.601` (mean LOBO `c* = 0.761`), stack weights: `ridge_enet=0.000`, `lightgbm=0.291`, `xgboost=0.136`, `catboost=0.573`, `cnn_bilstm=0.000`.
- **OP-16 Verification Suite (`test_bearing_op16.py`):** Verifies SHA-256 digests of all 17 official FEMTO-ST PRONOSTIA bearing directories and feature cache, exact official `Test_set` truncation counts & Table III RULs, bit-exact `0.000000e+00` hostile `+1e9` future-frame corruption invariance across tabular features, FPT/Paris-Law, and `L = 48` sequence tensors, shuffled-RUL null control, exact `< 1e-5` independent offline NPZ replay across all 10 models on BOTH Protocol A (`11`) and Protocol B (`170`) + Wilcoxon + Conformal, and generic hygiene (`0` em/en dashes, `0` hardcoded secrets/paths).
- **Honest Scientific Disclosures:** (1) Official IEEE PHM 2012 contains only `6` training bearings (`2` per operating condition) in Protocol A and `17` bearings total in Protocol B, creating substantial bearing-to-bearing metallurgical life variance (e.g. `Bearing1_3` vs `Bearing1_4` under identical `1800 RPM / 4000 N` load vary by `2.4x` in total life) and finite-sample variance in 17-bearing Wilcoxon p-values. (2) Optimizing for the asymmetric IEEE PHM 2012 Score (`4x` harsher late penalty) intentionally shifts point predictions early (`c* < 1`), lifting Protocol A IEEE Score (`0.3300` vs `0.0417` MSE-Only) and slashing dangerous late predictions on Protocol B (`27.1%` vs `42.9%`) while lifting mean LOBO IEEE Score (`0.2335` vs `0.2275`) and slashing LOBO MAPE (`71.3%` vs `83.6%`); however, because conservative shifting trades small early-side penalties on already-safe checkpoints to avoid catastrophic late misses, Protocol B 170-checkpoint paired Wilcoxon favors MSE-Only on median checkpoints (`67W-101L`, `p = 2.23e-03`) and 17-bearing Wilcoxon is statistically tied (`8W-9L`, `p = 0.963`), whereas **BW-BEARING-PRISM** significantly outperforms `Ablation (No-PhysicsEnvelope)` (`104W-64L`, `p = 4.74e-03`), `1D-CNN/BiLSTM` (`126W-43L`, `p = 2.34e-08`), and `Paris-Law` (`127W-42L`, `p = 7.03e-09`) on LOBO-170. Both IEEE Score and MAE/RMSE/MAPE are disclosed verbatim side by side. (3) Accelerated PRONOSTIA rig failures (20g vibration threshold in 2-8 hours) run orders of magnitude faster than industrial rotating machinery; field deployment requires site-specific failure-threshold recalibration.

![BW-BEARING-PRISM IEEE PHM 2012 Dashboard](results/bw_bearing_prism_dashboard.png)
