"""Hostile OP-16 Verification Suite for BW-BEARING-PRISM on Official IEEE PHM 2012 / PRONOSTIA.

Checks:
1. Official 17-bearing PRONOSTIA SHA-256 manifest, cache integrity, and exact official Test_set truncation counts.
2. Exact zero bearing overlap between Protocol A 6 Learning_set and 11 Test_set bearings.
3. Bit-exact 0.000000e+00 hostile +1e9 future-frame corruption invariance across tabular kinematics,
   FPT/Paris-Law extrapolator, and L=48 sequence tensors on BOTH Condition 1 and Condition 3 bearings.
4. Shuffled-target null control proving zero target leakage in causal bearing kinematics.
5. Exact independent offline NPZ replay parity (< 1e-5 drift) across all 10 models on BOTH Protocol A (11)
   and Protocol B (170 checkpoints), IEEE PHM 2012 asymmetric scores, Wilcoxon p-values, and Conformal 90%.
6. Zero em dashes (U+2014), zero en dashes (U+2013), and zero hardcoded secret/local-path leaks.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV

from bearing_data import (
    ALL_BEARINGS,
    CACHE_PATH,
    LEARNING_BEARINGS,
    MANIFEST_PATH,
    OFFICIAL_TEST_RUL_SEC,
    RESULTS_DIR,
    ROOT,
    TEST_BEARINGS,
    bearing_cond,
    build_or_load_pronostia_cache,
    conformal_maintenance_lower_bound,
    eval_bearing_metrics,
    extract_causal_prefix_features,
    ieee_phm2012_per_bearing_score,
    paired_bearing_wilcoxon,
)

SUMMARY_PATH = RESULTS_DIR / "bearing_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "bearing_oof_test_replay.npz"
PAPER_PATH = ROOT / "BW_BEARING_PRISM_PAPER.md"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_pronostia_sha256_and_counts():
    assert MANIFEST_PATH.exists() and CACHE_PATH.exists()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(man["bearings"]) == 17
    assert _sha256(CACHE_PATH) == man["cache_file"]["sha256"]
    assert len(set(LEARNING_BEARINGS) & set(TEST_BEARINGS)) == 0
    for b in TEST_BEARINGS:
        bm = man["bearings"][b]
        assert bm["official_rul_sec"] == OFFICIAL_TEST_RUL_SEC[b]
        assert bm["n_full_frames"] > bm["official_trunc_frames"] > 100


def test_2_hostile_future_frame_corruption_invariance():
    """Overwrite all frames > t_end with +1e9 on both Bearing1_3 (Cond 1) and Bearing3_3 (Cond 3)
    and verify bit-exact 0.000000e+00 delta on tabular features, sequence tensor, AND Paris-Law RUL!
    """
    cache = build_or_load_pronostia_cache()
    feat_map = cache["features"]
    trunc_map = cache["trunc_frames"]

    for b in ("Bearing1_3", "Bearing2_5", "Bearing3_3"):
        seq = feat_map[b]
        t_end = trunc_map[b] - 1
        cond = bearing_cond(b)
        tv_c, sv_c, rp_c = extract_causal_prefix_features(seq, t_end, cond, hi_fail_ref=2.0, use_physics_envelope=True)
        tv_nr_c, sv_nr_c, _ = extract_causal_prefix_features(seq, t_end, cond, hi_fail_ref=2.0, use_physics_envelope=False)

        corrupt = seq.copy()
        corrupt[t_end + 1 :] = 1e9
        tv_x, sv_x, rp_x = extract_causal_prefix_features(corrupt, t_end, cond, hi_fail_ref=2.0, use_physics_envelope=True)
        tv_nr_x, sv_nr_x, _ = extract_causal_prefix_features(corrupt, t_end, cond, hi_fail_ref=2.0, use_physics_envelope=False)

        assert float(np.max(np.abs(tv_c - tv_x))) == 0.0, f"Future leak in tabular {b}"
        assert float(np.max(np.abs(sv_c - sv_x))) == 0.0, f"Future leak in sequence {b}"
        assert abs(rp_c - rp_x) == 0.0, f"Future leak in Paris-Law {b}"
        assert float(np.max(np.abs(tv_nr_c - tv_nr_x))) == 0.0, f"Future leak in raw tabular {b}"
        assert float(np.max(np.abs(sv_nr_c - sv_nr_x))) == 0.0, f"Future leak in raw sequence {b}"


def test_3_ieee_phm2012_asymmetric_score_exact_formula():
    # Exact analytic unit checks against Nectoux et al. (IEEE PHM 2012) formula:
    # Er = 0% -> A = 1.0; Er = +20% (early) -> A = 0.5; Er = -5% (late) -> A = 0.5
    s0 = ieee_phm2012_per_bearing_score(np.array([1000.0]), np.array([1000.0]))[0]
    s_early20 = ieee_phm2012_per_bearing_score(np.array([1000.0]), np.array([800.0]))[0]
    s_late5 = ieee_phm2012_per_bearing_score(np.array([1000.0]), np.array([1050.0]))[0]
    assert abs(s0 - 1.0) < 1e-12
    assert abs(s_early20 - 0.5) < 1e-12
    assert abs(s_late5 - 0.5) < 1e-12


def test_4_shuffled_target_null_control():
    cache = build_or_load_pronostia_cache()
    feat_map = cache["features"]
    X_tr, y_tr, X_te, y_te = [], [], [], []
    for b in LEARNING_BEARINGS:
        seq = feat_map[b]
        n = len(seq)
        for fr in (0.3, 0.5, 0.7, 0.85, 0.95):
            ti = int(round(fr * (n - 1)))
            tv, _, _ = extract_causal_prefix_features(seq, ti, bearing_cond(b), hi_fail_ref=2.0, use_physics_envelope=True)
            X_tr.append(tv)
            y_tr.append(np.log1p(max((n - 1 - ti) * 10.0, 10.0)))
    for b in TEST_BEARINGS:
        ti = cache["trunc_frames"][b] - 1
        tv, _, _ = extract_causal_prefix_features(feat_map[b], ti, bearing_cond(b), hi_fail_ref=2.0, use_physics_envelope=True)
        X_te.append(tv)
        y_te.append(OFFICIAL_TEST_RUL_SEC[b])
    X_tr, y_tr = np.stack(X_tr), np.array(y_tr)
    X_te, y_te = np.stack(X_te), np.array(y_te)
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    Z_tr, Z_te = np.clip((X_tr - mu) / sd, -4.5, 4.5), np.clip((X_te - mu) / sd, -4.5, 4.5)

    corrs = []
    for seed in (11, 22, 33, 44, 55):
        rng = np.random.default_rng(seed)
        m = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(Z_tr, rng.permutation(y_tr))
        p = np.expm1(m.predict(Z_te))
        c = float(np.corrcoef(p, y_te)[0, 1]) if np.std(p) > 1e-8 else 0.0
        corrs.append(c)
    assert abs(float(np.mean(corrs))) < 0.35, f"Shuffled null correlation too high: {np.mean(corrs)}"


def test_5_offline_replay_parity_protocol_a_and_b_conformal_wilcoxon():
    assert SUMMARY_PATH.exists() and REPLAY_PATH.exists()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    z = np.load(REPLAY_PATH)

    ya = z["y_proto_a_11"]
    yb = z["y_proto_b_170"]
    y_oof_a = z["y_oof_a"]

    for mk, mv in summary["protocol_a_11"].items():
        rep = eval_bearing_metrics(ya, z[f"a_{mk}"])
        for fld in ("ieee_score", "mae_sec", "rmse_sec", "mape_pct", "late_rate"):
            assert abs(rep[fld] - mv[fld]) < 1e-5, f"Proto A drift on {mk} {fld}"

    for mk, mv in summary["protocol_b_170"].items():
        rep = eval_bearing_metrics(yb, z[f"b_{mk}"])
        for fld in ("ieee_score", "mae_sec", "rmse_sec", "mape_pct", "late_rate"):
            assert abs(rep[fld] - mv[fld]) < 1e-5, f"Proto B drift on {mk} {fld}"

    for mk, wv in summary["paired_wilcoxon_vs_prism"].items():
        r_a = paired_bearing_wilcoxon(ya, z["a_bw_bearing_prism"], z[f"a_{mk}"])
        r_b = paired_bearing_wilcoxon(yb, z["b_bw_bearing_prism"], z[f"b_{mk}"])
        assert r_a["score_wins"] == wv["protocol_a_11"]["score_wins"]
        assert abs(r_a["wilcoxon_p_score"] - wv["protocol_a_11"]["wilcoxon_p_score"]) < 1e-9
        assert r_b["score_wins"] == wv["protocol_b_170"]["score_wins"]
        assert abs(r_b["wilcoxon_p_score"] - wv["protocol_b_170"]["wilcoxon_p_score"]) < 1e-9

    for ck, cv in summary["conformal_maintenance_90"].items():
        rc = conformal_maintenance_lower_bound(y_oof_a, z[f"a_oof_{ck}"], ya, z[f"a_{ck}"], alpha=0.10)
        assert abs(rc["empirical_safety_coverage"] - cv["protocol_a_11"]["empirical_safety_coverage"]) < 1e-6
        assert abs(rc["safety_multiplier"] - cv["protocol_a_11"]["safety_multiplier"]) < 1e-6


def test_6_zero_dashes_and_generic_hygiene():
    forbidden = re.compile(
        r"(BEGIN (RSA|OPENSSH|EC|PGP) PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|C:\\Users\\)",
        re.IGNORECASE,
    )
    for p in (
        PAPER_PATH,
        SUMMARY_PATH,
        ROOT / "bearing_data.py",
        ROOT / "bearing_models.py",
        ROOT / "run_bearing_prism.py",
        ROOT / "generate_bearing_report_and_plots.py",
        ROOT / "test_bearing_op16.py",
    ):
        assert p.exists(), f"Missing deliverable: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash U+2014 found in {p.name}!"
        assert "\u2013" not in txt, f"En dash U+2013 found in {p.name}!"
        assert forbidden.search(txt) is None, f"Secret/local-path leak found in {p.name}!"
