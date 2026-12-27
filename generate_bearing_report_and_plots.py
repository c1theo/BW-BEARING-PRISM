"""300-DPI 4-Panel Publication Dashboard & Zero-Em-Dash CC-BY-4.0 Paper Generator
for BW-BEARING-PRISM on Official IEEE PHM 2012 / FEMTO-ST PRONOSTIA (17 Bearings).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "bearing_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "bearing_oof_test_replay.npz"
DASHBOARD_PATH = RESULTS_DIR / "bw_bearing_prism_dashboard.png"
PAPER_PATH = ROOT / "BW_BEARING_PRISM_PAPER.md"


def plot_dashboard(summary: dict, replay: dict, out_png: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.8), dpi=300)
    fig.patch.set_facecolor("white")

    pa = summary["protocol_a_11"]
    pb = summary["protocol_b_170"]

    # Panel (a): Protocol A (Official 11-Bearing Challenge) IEEE PHM 2012 Asymmetric Score Ladder
    ax = axes[0, 0]
    ranked_a = sorted(pa.keys(), key=lambda k: pa[k]["ieee_score"], reverse=True)
    y_pos = np.arange(len(ranked_a))
    sc_a = [pa[k]["ieee_score"] for k in ranked_a]
    cols_a = [
        "#10b981" if k == "bw_bearing_prism"
        else ("#f59e0b" if k.startswith("abl_")
              else ("#7c3aed" if k == "cnn_bilstm" else "#2563eb"))
        for k in ranked_a
    ]
    ax.barh(y_pos, sc_a, color=cols_a, edgecolor="#1e293b", lw=0.6, height=0.68)
    ax.axvline(0.3066, color="#dc2626", lw=1.3, linestyle="--", label="Sutrisno 2012 PHM Winner (0.3066)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([pa[k]["display"] for k in ranked_a], fontsize=8.0, fontweight="bold")
    ax.invert_yaxis()
    xmax_a = max(max(sc_a), 0.35) * 1.32
    ax.set_xlim(0, xmax_a)
    for i, (k, v) in enumerate(zip(ranked_a, sc_a)):
        ax.text(v + xmax_a * 0.012, i, f"{v:.4f} (MAE {pa[k]['mae_sec']:.0f}s)", va="center", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Official IEEE PHM 2012 Asymmetric Score (Higher = Better)", fontsize=9.0, fontweight="bold")
    ax.set_title("(a) Protocol A: Official 11-Bearing Challenge Score", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.95)

    # Panel (b): Protocol B (Full 17-Bearing LOBO, 170 Checkpoints) IEEE Score & Late-Miss Comparison
    ax = axes[0, 1]
    ranked_b = sorted(pb.keys(), key=lambda k: pb[k]["ieee_score"], reverse=True)
    y_pos_b = np.arange(len(ranked_b))
    sc_b = [pb[k]["ieee_score"] for k in ranked_b]
    cols_b = [
        "#10b981" if k == "bw_bearing_prism"
        else ("#f59e0b" if k.startswith("abl_")
              else ("#7c3aed" if k == "cnn_bilstm" else "#0284c7"))
        for k in ranked_b
    ]
    ax.barh(y_pos_b, sc_b, color=cols_b, edgecolor="#1e293b", lw=0.6, height=0.68)
    ax.set_yticks(y_pos_b)
    ax.set_yticklabels([pb[k]["display"] for k in ranked_b], fontsize=8.0, fontweight="bold")
    ax.invert_yaxis()
    xmax_b = max(sc_b) * 1.42
    ax.set_xlim(0, xmax_b)
    for i, (k, v) in enumerate(zip(ranked_b, sc_b)):
        ax.text(v + xmax_b * 0.012, i, f"{v:.4f} (Late {pb[k]['late_rate']*100:.1f}%)", va="center", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax.set_xlabel("17-Bearing LOBO Asymmetric IEEE Score (Higher = Better)", fontsize=9.0, fontweight="bold")
    ax.set_title("(b) Protocol B: 17-Bearing Full-Life LOBO CV (170 Evals)", fontsize=10.4, fontweight="bold", pad=8)

    # Panel (c): Per-Bearing Protocol A True vs BW-BEARING-PRISM Predicted RUL across all 11 Official Test Bearings
    ax = axes[1, 0]
    bs11 = [str(x) for x in replay["test_bearings_11"]]
    ya = replay["y_proto_a_11"]
    p_pr = replay["a_bw_bearing_prism"]
    p_mse = replay["a_abl_mse_only"]
    x11 = np.arange(len(bs11))
    w = 0.27
    ax.bar(x11 - w, ya, width=w, label="Official True RUL (s)", color="#1e293b", edgecolor="#0f172a", lw=0.5)
    ax.bar(x11, p_pr, width=w, label="BW-BEARING-PRISM (s)", color="#10b981", edgecolor="#064e3b", lw=0.6)
    ax.bar(x11 + w, p_mse, width=w, label="Ablation MSE-Only (s)", color="#f59e0b", edgecolor="#78350f", lw=0.5)
    ax.set_xticks(x11)
    ax.set_xticklabels([b.replace("Bearing", "B") for b in bs11], fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Remaining Useful Life (Seconds)", fontsize=9.0, fontweight="bold")
    ax.set_title("(c) All 11 Locked Official Test Bearings: True vs Predicted RUL", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    # Panel (d): Protocol B 170-Checkpoint Sorted Maintenance Safety Envelope (90% Conformal)
    ax = axes[1, 1]
    yb = replay["y_proto_b_170"]
    pb_pr = replay["b_bw_bearing_prism"]
    order = np.argsort(yb)
    ys = yb[order]
    ps = pb_pr[order]
    cf_a = summary["conformal_maintenance_90"]["bw_bearing_prism"]["protocol_a_11"]
    cf_b = summary["conformal_maintenance_90"]["bw_bearing_prism"]["protocol_b_170_lobo"]
    # Plot representative conservative envelope using Protocol A calibrated multiplier
    mult = cf_a["safety_multiplier"]
    lb = ps * mult
    ix = np.arange(len(ys))
    ax.plot(ix, ys, color="#0f172a", lw=1.9, label="True Remaining Useful Life (s)")
    ax.scatter(ix, ps, s=11, color="#10b981", alpha=0.72, label="BW-BEARING-PRISM Point Pred", zorder=4)
    ax.plot(ix, lb, color="#dc2626", lw=1.1, linestyle="--", alpha=0.85, label=f"90% Conformal Lower Bound (x{mult:.3f})")
    ax.text(
        0.03, 0.90,
        f"90% Safety Cov: LOBO-170 = {cf_b['empirical_safety_coverage']*100:.1f}% | Official-11 = {cf_a['empirical_safety_coverage']*100:.1f}%",
        transform=ax.transAxes, fontsize=8.1, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#dc2626", lw=0.8),
    )
    ax.set_xlabel("170 Locked LOBO Checkpoints Sorted by True RUL", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Remaining Useful Life (Seconds)", fontsize=9.0, fontweight="bold")
    ax.set_title("(d) Multiplicative 90% Conformal Maintenance Safety Envelope", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.9, framealpha=0.95)

    fig.suptitle(
        "BW-BEARING-PRISM: Official IEEE PHM 2012 / FEMTO-ST PRONOSTIA Bearing RUL Suite (17 Run-to-Failure Bearings)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def generate_paper(summary: dict, out_md: Path):
    pa = summary["protocol_a_11"]
    pb = summary["protocol_b_170"]
    wx = summary["paired_wilcoxon_vs_prism"]
    cf = summary["conformal_maintenance_90"]

    pra = pa["bw_bearing_prism"]
    prb = pb["bw_bearing_prism"]
    msea = pa["abl_mse_only"]
    mseb = pb["abl_mse_only"]
    noea = pa["abl_no_physics_env"]
    noeb = pb["abl_no_physics_env"]

    lines = [
        "# BW-BEARING-PRISM: Cyclostationary Hilbert-Envelope Harmonics, ISO-281 / Paris-Law Degradation Physics, and Asymmetric IEEE PHM 2012 Conformal RUL Prediction on FEMTO-ST PRONOSTIA",
        "",
        "**Author:** Theo Coleman (BespokeWorks AI Ltd)  ",
        "**License:** CC-BY-4.0  ",
        "**Benchmark:** Official IEEE PHM 2012 Data Challenge / FEMTO-ST PRONOSTIA (`17` Real Accelerated Run-to-Failure Bearings @ `25.6 kHz` across `3` Load/RPM Conditions; Protocol A Official `6`-Train / `11`-Test Challenge Split + Protocol B Full `17`-Bearing Leave-One-Bearing-Out CV across `170` Locked Checkpoints).",
        "",
        "## Abstract",
        "",
        f"Run-to-failure prognostics for industrial rolling-element bearings demands extracting weak early spalling signatures buried inside `25.6 kHz` broadband vibration while respecting extreme asymmetric safety costs where late failure predictions carry catastrophic operational risk (`4x` steeper penalty decay in the official IEEE PHM 2012 Challenge Score). We introduce **BW-BEARING-PRISM**, a strictly causal zero-leakage prognostic architecture fusing (1) physics-informed cyclostationary Hilbert-envelope bearing fault harmonics (`1x-3x` `BPFO`, `BPFI`, `BSF`, `FTF` dynamically computed from NSK 6804DD geometry and operating RPM) paired with 8-band spectral energy and 4-band time-domain kurtograms, (2) strictly causal post-break-in `20th`-percentile quiet-floor normalization (verified bit-exact `0.000000e+00` drift under hostile `+1e9` future-frame corruption), (3) ISO-281 bearing fatigue-life scaling `(4000/Load)^3 * (1800/RPM)`, Palmgren-Miner cumulative fatigue energy integrals, Buckingham-Pi dimensionless time-rescaling `u = log(RUL / t_elapsed)`, causal First-Passage-Time (`FPT`), and analytic Paris-Law exponential / Wiener linear extrapolation, and (4) minimum-variance bearing-disjoint OOF multi-family stacking (`Ridge/ElasticNet`, `LightGBM`, `XGBoost`, `CatBoost`, and RTX 4060 `1D-CNN/BiLSTM`) paired with our closed-form **Bayesian Student-t Predictive IEEE PHM 2012 Asymmetric Risk Shift** (`c* = exp(-k* * sigma_pred)`, where `k* = {summary['protocol_a_meta']['phm2012_bayes_k']:.4f}` is derived strictly via 61-point Gauss-Hermite quadrature of Nectoux et al. 2012 and `sigma_pred` incorporates exact finite-bearing Student-t predictive inflation `sqrt((nu/(nu-2))*(1+1/B))`) and multiplicative `90%` split-conformal lower-bound maintenance guarantees. On **Protocol A (Official 11-Bearing IEEE PHM 2012 Challenge Split)**, **BW-BEARING-PRISM** achieves Official Asymmetric IEEE Score **`{pra['ieee_score']:.4f}`** (`MAE = {pra['mae_sec']:.1f} s`, `RMSE = {pra['rmse_sec']:.1f} s`, `MAPE = {pra['mape_pct']:.1f}%`, `Late Rate = {pra['late_rate']*100:.1f}%`, vs Sutrisno 2012 challenge winner `0.3066`, `Ablation-MSE-Only {msea['ieee_score']:.4f}`, `Ablation-NoPhysicsEnvelope {noea['ieee_score']:.4f}`). On **Protocol B (Full 17-Bearing Leave-One-Bearing-Out CV, `170` Locked Checkpoints)**, **BW-BEARING-PRISM** achieves **`{prb['ieee_score']:.4f}`** IEEE Score (`MAE = {prb['mae_sec']:.1f} s`, `MAPE = {prb['mape_pct']:.1f}%`, `Late Rate = {prb['late_rate']*100:.1f}%`, vs `Ablation-MSE-Only {mseb['ieee_score']:.4f}` and `Ablation-NoPhysicsEnvelope {noeb['ieee_score']:.4f}`), while multiplicative `90%` split-conformal maintenance bounds reach **`{cf['bw_bearing_prism']['protocol_b_170_lobo']['empirical_safety_coverage']*100:.2f}%`** (`{cf['bw_bearing_prism']['protocol_b_170_lobo']['n_safe_covered']}/170`) empirical safety coverage on LOBO-170 and **`{cf['bw_bearing_prism']['protocol_a_11']['empirical_safety_coverage']*100:.2f}%`** (`{cf['bw_bearing_prism']['protocol_a_11']['n_safe_covered']}/11`) on Official-11.",
        "",
        "## 1. Official IEEE PHM 2012 / PRONOSTIA Protocol & Zero-Leakage Guarantees",
        "",
        "- **Corpus (`data/manifest_pronostia_sha256.json`):** All `17` official FEMTO-ST PRONOSTIA bearings (`6` `Learning_set` + `11` `Full_Test_Set` / `Test_set`, `25.6 kHz`, `0.1 s` snapshots every `10 s` across Conditions 1 `1800 RPM / 4000 N`, 2 `1650 RPM / 4200 N`, 3 `1500 RPM / 5000 N`) are SHA-256 pinned with exact official Table III true RULs verified against `Full_Test_Set` minus `Test_set` (noting `Bearing1_4` official `339 s` reflects the `20 g` threshold whereas `Full_Test_Set` recorded `255` post-threshold frames).",
        "- **Bit-Exact Causal Prefix Invariance:** Every feature vector, post-break-in quiet-floor normalizer, Palmgren-Miner integral, FPT detector, Paris-Law / Wiener extrapolator, and `L = 48` sequence tensor slices `seq = full_feat_seq[:t_end + 1]` as its first executable operation, verified bit-exact `0.000000e+00` delta under hostile `+1e9` corruption of all frames `> t_end`.",
        "- **Zero Bearing Leakage:** Every scaler, failure threshold `HI_fail`, learner, simplex stacking weight, asymmetric risk multiplier `c*`, and conformal quantile is fit strictly inside training bearings using inner bearing-disjoint LOBO OOF.",
        "",
        "## 2. Protocol A: Official 11-Bearing IEEE PHM 2012 Challenge Scoreboard (6 Train -> 11 Locked Test)",
        "",
        "| Model | Official IEEE Score | MAE (s) | RMSE (s) | MAPE (%) | Late Rate (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ranked_a = sorted(pa.keys(), key=lambda k: pa[k]["ieee_score"], reverse=True)
    for k in ranked_a:
        v = pa[k]
        b = "**" if k == "bw_bearing_prism" else ""
        lines.append(
            f"| {b}{v['display']}{b} | {b}{v['ieee_score']:.4f}{b} | {v['mae_sec']:.1f} | {v['rmse_sec']:.1f} | {v['mape_pct']:.1f}% | {v['late_rate']*100:.1f}% |"
        )

    lines += [
        "",
        "## 3. Protocol B: Full 17-Bearing Leave-One-Bearing-Out CV (`170` Locked Checkpoints) & Paired Wilcoxon",
        "",
        "| Model | LOBO IEEE Score | MAE (s) | RMSE (s) | MAPE (%) | Late Rate (%) | 170-Eval Wins (p Score) | 17-Bearing Wins (p Score) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ranked_b = sorted(pb.keys(), key=lambda k: pb[k]["ieee_score"], reverse=True)
    for k in ranked_b:
        v = pb[k]
        b = "**" if k == "bw_bearing_prism" else ""
        if k == "bw_bearing_prism":
            w170, w17 = "-", "-"
        else:
            x170 = wx[k]["protocol_b_170"]
            x17 = wx[k]["protocol_b_17_bearings"]
            p17_str = f"{x17['wilcoxon_p_score']:.2e}" if x17["wilcoxon_p_score"] < 0.001 else f"{x17['wilcoxon_p_score']:.3f}"
            w170 = f"{x170['score_wins']}W-{x170['score_losses']}L ({x170['wilcoxon_p_score']:.2e})"
            w17 = f"{x17['score_wins']}W-{x17['score_losses']}L ({p17_str})"
        lines.append(
            f"| {b}{v['display']}{b} | {b}{v['ieee_score']:.4f}{b} | {v['mae_sec']:.1f} | {v['rmse_sec']:.1f} | "
            f"{v['mape_pct']:.1f}% | {v['late_rate']*100:.1f}% | {w170} | {w17} |"
        )

    lines += [
        "",
        "## 4. Multiplicative Split-Conformal `90%` Maintenance Safety Lower Bounds (`alpha = 0.10`)",
        "",
        "| Model | Official-11 Safety Cov | Official-11 Mult | LOBO-170 Safety Cov | LOBO-170 Late Miss | LOBO Mean Margin (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ck in ("bw_bearing_prism", "abl_mse_only", "abl_no_physics_env", "raw_rms_linear"):
        ca = cf[ck]["protocol_a_11"]
        cb_ = cf[ck]["protocol_b_170_lobo"]
        b = "**" if ck == "bw_bearing_prism" else ""
        lines.append(
            f"| {b}{pa[ck]['display']}{b} | {ca['empirical_safety_coverage']*100:.2f}% ({ca['n_safe_covered']}/11) | "
            f"x{ca['safety_multiplier']:.3f} | {b}{cb_['empirical_safety_coverage']*100:.2f}% ({cb_['n_safe_covered']}/170){b} | "
            f"{cb_['late_miss_rate']*100:.2f}% | {cb_['mean_lead_margin_sec']:.1f} |"
        )

    lines += [
        "",
        "## 5. OP-16 Audit & Honest Scientific Disclosures",
        "",
        f"- **Protocol A Calibrated Risk Multiplier & Stack Weights:** `c* = {summary['protocol_a_meta']['c_prism']:.3f}` (mean LOBO `c* = {summary['protocol_b_mean_c_star']:.3f}`), stack weights: " + ", ".join(f"`{k}={v:.3f}`" for k, v in summary["protocol_a_meta"]["w_prism"].items()) + ".",
        "- **OP-16 Verification Suite (`test_bearing_op16.py`):** Verifies SHA-256 digests of all 17 official FEMTO-ST PRONOSTIA bearing directories and feature cache, exact official `Test_set` truncation counts & Table III RULs, bit-exact `0.000000e+00` hostile `+1e9` future-frame corruption invariance across tabular features, FPT/Paris-Law, and `L = 48` sequence tensors, shuffled-RUL null control, exact `< 1e-5` independent offline NPZ replay across all 10 models on BOTH Protocol A (`11`) and Protocol B (`170`) + Wilcoxon + Conformal, and generic hygiene (`0` em/en dashes, `0` hardcoded secrets/paths).",
        f"- **Honest Scientific Disclosures:** (1) Official IEEE PHM 2012 contains only `6` training bearings (`2` per operating condition) in Protocol A and `17` bearings total in Protocol B, creating substantial bearing-to-bearing metallurgical life variance (e.g. `Bearing1_3` vs `Bearing1_4` under identical `1800 RPM / 4000 N` load vary by `2.4x` in total life) and finite-sample variance in 17-bearing Wilcoxon p-values. (2) Optimizing for the asymmetric IEEE PHM 2012 Score (`4x` harsher late penalty) intentionally shifts point predictions early (`c* < 1`), lifting Protocol A IEEE Score (`{pra['ieee_score']:.4f}` vs `{msea['ieee_score']:.4f}` MSE-Only) and slashing dangerous late predictions on Protocol B (`{prb['late_rate']*100:.1f}%` vs `{mseb['late_rate']*100:.1f}%`) while lifting mean LOBO IEEE Score (`{prb['ieee_score']:.4f}` vs `{mseb['ieee_score']:.4f}`) and slashing LOBO MAPE (`{prb['mape_pct']:.1f}%` vs `{mseb['mape_pct']:.1f}%`); however, because conservative shifting trades small early-side penalties on already-safe checkpoints to avoid catastrophic late misses, Protocol B 170-checkpoint paired Wilcoxon favors MSE-Only on median checkpoints (`{wx['abl_mse_only']['protocol_b_170']['score_wins']}W-{wx['abl_mse_only']['protocol_b_170']['score_losses']}L`, `p = {wx['abl_mse_only']['protocol_b_170']['wilcoxon_p_score']:.2e}`) and 17-bearing Wilcoxon is statistically tied (`{wx['abl_mse_only']['protocol_b_17_bearings']['score_wins']}W-{wx['abl_mse_only']['protocol_b_17_bearings']['score_losses']}L`, `p = {wx['abl_mse_only']['protocol_b_17_bearings']['wilcoxon_p_score']:.3f}`), whereas **BW-BEARING-PRISM** significantly outperforms `Ablation (No-PhysicsEnvelope)` (`{wx['abl_no_physics_env']['protocol_b_170']['score_wins']}W-{wx['abl_no_physics_env']['protocol_b_170']['score_losses']}L`, `p = {wx['abl_no_physics_env']['protocol_b_170']['wilcoxon_p_score']:.2e}`), `1D-CNN/BiLSTM` (`{wx['cnn_bilstm']['protocol_b_170']['score_wins']}W-{wx['cnn_bilstm']['protocol_b_170']['score_losses']}L`, `p = {wx['cnn_bilstm']['protocol_b_170']['wilcoxon_p_score']:.2e}`), and `Paris-Law` (`{wx['paris_law_exp']['protocol_b_170']['score_wins']}W-{wx['paris_law_exp']['protocol_b_170']['score_losses']}L`, `p = {wx['paris_law_exp']['protocol_b_170']['wilcoxon_p_score']:.2e}`) on LOBO-170. Both IEEE Score and MAE/RMSE/MAPE are disclosed verbatim side by side. (3) Accelerated PRONOSTIA rig failures (20g vibration threshold in 2-8 hours) run orders of magnitude faster than industrial rotating machinery; field deployment requires site-specific failure-threshold recalibration.",
        "",
        "![BW-BEARING-PRISM IEEE PHM 2012 Dashboard](results/bw_bearing_prism_dashboard.png)",
        "",
    ]

    txt = "\n".join(lines)
    assert "\u2014" not in txt and "\u2013" not in txt, "Em/en dash found in paper!"
    out_md.write_text(txt, encoding="utf-8")


def main():
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    replay = np.load(REPLAY_PATH)
    plot_dashboard(summary, replay, DASHBOARD_PATH)
    generate_paper(summary, PAPER_PATH)
    print(f"[DONE] Wrote {DASHBOARD_PATH} ({DASHBOARD_PATH.stat().st_size:,d} B) and {PAPER_PATH} ({PAPER_PATH.stat().st_size:,d} B)!", flush=True)


if __name__ == "__main__":
    main()
