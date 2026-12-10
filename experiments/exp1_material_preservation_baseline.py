"""Experiment 1 (Saran 1 Evaluation): Material-Preserved 8-Class Baseline.

Evaluates keeping all 4 roof materials (Atap_Genteng, Atap_Seng_Cerah,
Atap_Seng_Karat, Atap_Asbes_Beton) + 4 environment classes using the
exact 38 baseline features from notebook 08, and decomposes roof errors
into within-roof material confusion vs roof-to-nonroof confusion.
"""

import json
import time
import numpy as np
import pandas as pd

from common_obia import (
    CLASS_META,
    EXP_OUT_DIR,
    GT_CSV,
    ROOF_CLASS_IDS,
    SCALE,
    build_labeled_dataset,
    evaluate_rf_5fold,
    extract_baseline_38_features,
    load_calibration,
    load_kelurahan_rasters,
    render_material_map,
    run_slic_segmentation,
)


def decompose_roof_errors(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Break down roof-class errors into within-roof vs roof-to-nonroof."""
    is_roof_true = np.isin(y_true, list(ROOF_CLASS_IDS))
    is_roof_pred = np.isin(y_pred, list(ROOF_CLASS_IDS))

    roof_total = int(is_roof_true.sum())
    roof_errors = is_roof_true & (y_true != y_pred)
    n_roof_err = int(roof_errors.sum())

    within_roof_err = int((roof_errors & is_roof_pred).sum())
    to_nonroof_err = int((roof_errors & ~is_roof_pred).sum())

    karat_mask = y_true == 3
    karat_tot = int(karat_mask.sum())
    karat_as_genteng = int((karat_mask & (y_pred == 1)).sum())
    karat_as_other_roof = int((karat_mask & np.isin(y_pred, [2, 4])).sum())
    karat_as_nonroof = int((karat_mask & ~is_roof_pred).sum())

    return {
        "roof_gt_total": roof_total,
        "roof_error_total": n_roof_err,
        "within_roof_material_errors": within_roof_err,
        "within_roof_error_share_pct": round(within_roof_err / max(n_roof_err, 1) * 100.0, 2),
        "roof_to_nonroof_errors": to_nonroof_err,
        "roof_to_nonroof_share_pct": round(to_nonroof_err / max(n_roof_err, 1) * 100.0, 2),
        "seng_karat_total": karat_tot,
        "seng_karat_pred_as_genteng": karat_as_genteng,
        "seng_karat_pred_as_other_roof": karat_as_other_roof,
        "seng_karat_pred_as_nonroof": karat_as_nonroof,
    }


def main():
    t0 = time.time()
    out_dir = EXP_OUT_DIR / "exp1_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_calib = load_calibration()
    df_gt = pd.read_csv(GT_CSV)

    kel_name = "Duri Selatan"
    gsd_m = float(df_calib.loc[df_calib["kelurahan"] == kel_name, "gsd_meter_per_pixel"].iloc[0])

    print(f"[Exp 1] Loading rasters & running SLIC for {kel_name} (GSD={gsd_m*100:.2f} cm/px)...")
    rasters = load_kelurahan_rasters(kel_name, gsd_m, SCALE)
    segs = run_slic_segmentation(rasters["rgb_smo"], rasters["roi_s"], rasters["gsd_s"])
    df_feat = extract_baseline_38_features(rasters, segs)

    assert not df_feat.isna().any().any(), "NaN found in baseline features!"

    df_train, gt_meta = build_labeled_dataset(df_gt, {kel_name: segs}, {kel_name: df_feat})
    feature_cols = [c for c in df_train.columns if c not in ("kelurahan", "seg_id", "class_id", "class_name")]
    X = df_train[feature_cols].values
    y = df_train["class_id"].values

    clf, y_oof, summary = evaluate_rf_5fold(
        X=X,
        y=y,
        feature_cols=feature_cols,
        out_dir=out_dir,
        exp_name="Exp 1: 8-Class Material Baseline (38 Features)",
        notes="Baseline 38 fitur identik Tahap 08; 4 material atap dipertahankan untuk pemodelan sebaran api.",
        extra_meta={"gt_meta": gt_meta},
    )

    err_decomp = decompose_roof_errors(y, y_oof)
    summary["error_decomposition"] = err_decomp
    summary["runtime_sec"] = round(time.time() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    decomp_txt = (
        "\n=== Dekomposisi Error Kelas Atap (OOF) ===\n"
        f"Total GT segmen atap               : {err_decomp['roof_gt_total']}\n"
        f"Total segmen atap salah prediksi   : {err_decomp['roof_error_total']}\n"
        f"  - Sesama material atap (tertukar): {err_decomp['within_roof_material_errors']} ({err_decomp['within_roof_error_share_pct']}%)\n"
        f"  - Atap tertukar menjadi non-atap : {err_decomp['roof_to_nonroof_errors']} ({err_decomp['roof_to_nonroof_share_pct']}%)\n"
        f"Detail Atap_Seng_Karat (n={err_decomp['seng_karat_total']}):\n"
        f"  - Jadi Atap_Genteng    : {err_decomp['seng_karat_pred_as_genteng']}\n"
        f"  - Jadi Atap_Seng/Asbes : {err_decomp['seng_karat_pred_as_other_roof']}\n"
        f"  - Jadi Non-Atap        : {err_decomp['seng_karat_pred_as_nonroof']}\n"
    )
    prev_report = (out_dir / "report.txt").read_text(encoding="utf-8")
    (out_dir / "report.txt").write_text(prev_report + decomp_txt, encoding="utf-8")

    preds_all = clf.predict(df_feat[feature_cols].values)
    df_comp = render_material_map(
        rasters["rgb_smo"],
        rasters["roi_s"],
        segs,
        df_feat["seg_id"].values,
        preds_all,
        out_dir / "Duri-Selatan_map.png",
        title="Exp 1 (Baseline 38 Fitur): Peta Material Atap Duri Selatan",
    )
    df_comp.to_csv(out_dir / "Duri-Selatan_composition.csv", index=False)

    print(f"[Exp 1] 8-Class CV Acc: {summary['cv_acc_mean']*100:.2f}% | Macro F1: {summary['cv_macro_f1_mean']*100:.2f}%")
    print(f"[Exp 1] Grouped 5-Class Acc: {summary['grouped_5_acc']*100:.2f}% | Macro F1: {summary['grouped_5_macro_f1']*100:.2f}%")
    print(f"[Exp 1] Seng Karat F1: {summary['seng_karat_f1']:.4f} | Air F1: {summary['air_f1']:.4f}")
    print(f"[Exp 1] Within-roof confusion share: {err_decomp['within_roof_error_share_pct']}% of roof errors")
    print(f"[Exp 1] Done in {summary['runtime_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
