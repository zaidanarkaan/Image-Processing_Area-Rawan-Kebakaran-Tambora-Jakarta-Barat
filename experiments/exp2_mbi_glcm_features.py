"""Experiment 2 (Saran 2): MBI + MSI + Vectorized GLCM Features (47 Features).

Implements:
- Morphological Building Index (MBI) & Morphological Shadow Index (MSI)
  adapted from Huang & Zhang (2012) for RGB VHR imagery using multi-scale,
  multi-direction linear differential morphological profiles.
- Fast exact per-segment Gray-Level Co-occurrence Matrix (GLCM) texture features
  adapted from Kuffer et al. (2016): Contrast, Dissimilarity, Homogeneity,
  Energy, and Entropy.
"""

import json
import time
import cv2
import numpy as np
import pandas as pd

from common_obia import (
    EXP_OUT_DIR,
    GT_CSV,
    SCALE,
    build_labeled_dataset,
    evaluate_rf_5fold,
    extract_baseline_38_features,
    load_calibration,
    load_kelurahan_rasters,
    render_material_map,
    run_slic_segmentation,
)


def _linear_se(length_px: int, angle_deg: int) -> np.ndarray:
    """Build a binary linear structuring element at 0, 45, 90, or 135 degrees."""
    L = max(3, int(length_px) | 1)
    if angle_deg == 0:
        return np.ones((1, L), dtype=np.uint8)
    if angle_deg == 90:
        return np.ones((L, 1), dtype=np.uint8)
    if angle_deg == 45:
        return np.fliplr(np.eye(L, dtype=np.uint8))
    if angle_deg == 135:
        return np.eye(L, dtype=np.uint8)
    raise ValueError(f"Unsupported angle: {angle_deg}")


def compute_mbi_msi(rgb_smo: np.ndarray, gsd_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute Morphological Building Index (MBI) and Shadow Index (MSI)."""
    brightness = np.max(rgb_smo, axis=2).astype(np.float32)
    scales_m = [3.0, 6.0, 10.0, 14.0]
    angles = [0, 45, 90, 135]

    mbi_accum = np.zeros_like(brightness, dtype=np.float32)
    msi_accum = np.zeros_like(brightness, dtype=np.float32)
    n_dmp = 0

    for angle in angles:
        prev_wth = None
        prev_bth = None
        for sm in scales_m:
            L = max(3, int(round(sm / gsd_s)) | 1)
            se = _linear_se(L, angle)
            opened = cv2.morphologyEx(brightness, cv2.MORPH_OPEN, se)
            closed = cv2.morphologyEx(brightness, cv2.MORPH_CLOSE, se)
            wth = brightness - opened
            bth = closed - brightness
            if prev_wth is not None:
                mbi_accum += np.abs(wth - prev_wth)
                msi_accum += np.abs(bth - prev_bth)
                n_dmp += 1
            prev_wth = wth
            prev_bth = bth

    mbi_map = (mbi_accum / max(n_dmp, 1)).astype(np.float32)
    msi_map = (msi_accum / max(n_dmp, 1)).astype(np.float32)
    return mbi_map, msi_map


def compute_fast_glcm_per_segment(
    gray_enh: np.ndarray,
    segs: np.ndarray,
    valid_ids: np.ndarray,
    levels: int = 16,
) -> pd.DataFrame:
    """Compute exact symmetric 4-direction GLCM properties per segment via bincount."""
    q = np.clip((gray_enh.astype(np.float32) * (levels / 256.0)).astype(np.int32), 0, levels - 1)
    max_id = int(segs.max())
    n_seg = len(valid_ids)
    seg_to_idx = np.full(max_id + 1, -1, dtype=np.int32)
    seg_to_idx[valid_ids] = np.arange(n_seg, dtype=np.int32)

    idx_map = seg_to_idx[segs]
    counts = np.zeros(n_seg * levels * levels, dtype=np.int64)
    stride_s = levels * levels

    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    H, W = segs.shape
    for dy, dx in offsets:
        y1a, y1b = max(0, -dy), min(H, H - dy)
        x1a, x1b = max(0, -dx), min(W, W - dx)
        y2a, y2b = y1a + dy, y1b + dy
        x2a, x2b = x1a + dx, x1b + dx

        s1 = idx_map[y1a:y1b, x1a:x1b]
        s2 = idx_map[y2a:y2b, x2a:x2b]
        mask = (s1 >= 0) & (s1 == s2)
        if not mask.any():
            continue

        s_valid = s1[mask].astype(np.int64)
        q1 = q[y1a:y1b, x1a:x1b][mask].astype(np.int64)
        q2 = q[y2a:y2b, x2a:x2b][mask].astype(np.int64)

        code_fwd = s_valid * stride_s + q1 * levels + q2
        code_rev = s_valid * stride_s + q2 * levels + q1
        counts += np.bincount(code_fwd, minlength=n_seg * stride_s)
        counts += np.bincount(code_rev, minlength=n_seg * stride_s)

    mat = counts.reshape(n_seg, levels, levels).astype(np.float64)
    totals = mat.sum(axis=(1, 2), keepdims=True)
    empty_mask = (totals[:, 0, 0] == 0)
    P = np.divide(mat, np.maximum(totals, 1.0))

    ii, jj = np.ogrid[0:levels, 0:levels]
    diff = ii - jj
    contrast = np.sum(P * (diff ** 2), axis=(1, 2))
    dissimilarity = np.sum(P * np.abs(diff), axis=(1, 2))
    homogeneity = np.sum(P / (1.0 + (diff ** 2)), axis=(1, 2))
    energy = np.sqrt(np.sum(P * P, axis=(1, 2)))
    entropy = -np.sum(np.where(P > 0, P * np.log2(np.maximum(P, 1e-12)), 0.0), axis=(1, 2))

    if empty_mask.any():
        homogeneity[empty_mask] = 1.0
        energy[empty_mask] = 1.0

    return pd.DataFrame({
        "seg_id": valid_ids,
        "glcm_contrast": contrast.astype(np.float32),
        "glcm_dissimilarity": dissimilarity.astype(np.float32),
        "glcm_homogeneity": homogeneity.astype(np.float32),
        "glcm_energy": energy.astype(np.float32),
        "glcm_entropy": entropy.astype(np.float32),
    })


def extract_47_features(rasters: dict, segs: np.ndarray) -> pd.DataFrame:
    """Extract 38 baseline features + 4 MBI/MSI + 5 GLCM = 47 features."""
    df_base = extract_baseline_38_features(rasters, segs)
    mbi_map, msi_map = compute_mbi_msi(rasters["rgb_smo"], rasters["gsd_s"])

    flat_seg = segs.ravel()
    max_id = int(flat_seg.max())
    valid_ids = df_base["seg_id"].values.astype(np.int64)
    cnt = np.bincount(flat_seg, minlength=max_id + 1).astype(np.float32)

    def seg_mean(arr: np.ndarray) -> np.ndarray:
        s = np.bincount(flat_seg, weights=arr.ravel(), minlength=max_id + 1)
        return s[valid_ids] / np.maximum(cnt[valid_ids], 1.0)

    def seg_std(arr: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(seg_mean(arr * arr) - m * m, 0.0))

    mbi_m = seg_mean(mbi_map)
    msi_m = seg_mean(msi_map)
    df_base["mbi_mean"] = mbi_m
    df_base["mbi_std"] = seg_std(mbi_map, mbi_m)
    df_base["msi_mean"] = msi_m
    df_base["msi_std"] = seg_std(msi_map, msi_m)

    gray_enh = cv2.cvtColor(rasters["bgr_enh_s"], cv2.COLOR_BGR2GRAY)
    df_glcm = compute_fast_glcm_per_segment(gray_enh, segs, valid_ids, levels=16)

    df_all = df_base.merge(df_glcm, on="seg_id", how="left")
    df_all = df_all.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df_all


def main():
    t0 = time.time()
    out_dir = EXP_OUT_DIR / "exp2_mbi_glcm"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_calib = load_calibration()
    df_gt = pd.read_csv(GT_CSV)
    kel_name = "Duri Selatan"
    gsd_m = float(df_calib.loc[df_calib["kelurahan"] == kel_name, "gsd_meter_per_pixel"].iloc[0])

    print(f"[Exp 2] Extracting 47 features (38 baseline + MBI/MSI + GLCM) for {kel_name}...")
    rasters = load_kelurahan_rasters(kel_name, gsd_m, SCALE)
    segs = run_slic_segmentation(rasters["rgb_smo"], rasters["roi_s"], rasters["gsd_s"])
    df_feat = extract_47_features(rasters, segs)

    assert not df_feat.isna().any().any(), "NaN found in 47-feature matrix!"

    df_train, gt_meta = build_labeled_dataset(df_gt, {kel_name: segs}, {kel_name: df_feat})
    feature_cols = [c for c in df_train.columns if c not in ("kelurahan", "seg_id", "class_id", "class_name")]
    X = df_train[feature_cols].values
    y = df_train["class_id"].values

    clf, _, summary = evaluate_rf_5fold(
        X=X,
        y=y,
        feature_cols=feature_cols,
        out_dir=out_dir,
        exp_name="Exp 2: Baseline + MBI/MSI + GLCM (47 Features)",
        notes="Menambahkan MBI/MSI multi-skala 4-arah (Huang & Zhang 2012) + 5 fitur GLCM per segmen (Kuffer et al. 2016).",
        extra_meta={"gt_meta": gt_meta},
    )

    exp1_sum_path = EXP_OUT_DIR / "exp1_baseline" / "summary.json"
    if exp1_sum_path.exists():
        b = json.loads(exp1_sum_path.read_text(encoding="utf-8"))
        summary["delta_vs_exp1"] = {
            "cv_acc_pct_pt": round((summary["cv_acc_mean"] - b["cv_acc_mean"]) * 100.0, 2),
            "macro_f1_pct_pt": round((summary["cv_macro_f1_mean"] - b["cv_macro_f1_mean"]) * 100.0, 2),
            "seng_karat_f1_diff": round(summary["seng_karat_f1"] - b["seng_karat_f1"], 4),
        }

    summary["runtime_sec"] = round(time.time() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    preds_all = clf.predict(df_feat[feature_cols].values)
    df_comp = render_material_map(
        rasters["rgb_smo"],
        rasters["roi_s"],
        segs,
        df_feat["seg_id"].values,
        preds_all,
        out_dir / "Duri-Selatan_map.png",
        title="Exp 2 (47 Fitur MBI+GLCM): Peta Material Atap Duri Selatan",
    )
    df_comp.to_csv(out_dir / "Duri-Selatan_composition.csv", index=False)

    print(f"[Exp 2] 8-Class CV Acc: {summary['cv_acc_mean']*100:.2f}% | Macro F1: {summary['cv_macro_f1_mean']*100:.2f}%")
    print(f"[Exp 2] Grouped 5-Class Acc: {summary['grouped_5_acc']*100:.2f}% | Macro F1: {summary['grouped_5_macro_f1']*100:.2f}%")
    print(f"[Exp 2] Seng Karat F1: {summary['seng_karat_f1']:.4f} | Air F1: {summary['air_f1']:.4f}")
    if "delta_vs_exp1" in summary:
        print(f"[Exp 2] Delta vs Exp 1: {summary['delta_vs_exp1']}")
    print(f"[Exp 2] Done in {summary['runtime_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
