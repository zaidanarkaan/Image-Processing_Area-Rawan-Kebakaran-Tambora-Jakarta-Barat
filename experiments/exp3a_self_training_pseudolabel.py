"""Experiment 3A (Saran 3A): Leakage-Free Self-Training & Active Uncertainty Sampling.

Evaluates Teacher-Student pseudo-labeling strictly inside 5-Fold Stratified CV
on Duri Selatan (no validation leakage), then performs cross-kelurahan inference
on Tanah Sereal (GSD 30.26 cm/px) and exports spatially diverse uncertain segments
for targeted human annotation.
"""

import json
import time
import numpy as np
import pandas as pd
from skimage.measure import regionprops_table
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from common_obia import (
    CLASS_META,
    EXP_OUT_DIR,
    GT_CSV,
    SCALE,
    build_labeled_dataset,
    compute_oof_metrics_and_save,
    load_calibration,
    load_kelurahan_rasters,
    make_rf,
    render_material_map,
    run_slic_segmentation,
)
from exp2_mbi_glcm_features import extract_47_features


def select_pseudo_labels(
    teacher,
    X_unlabeled: np.ndarray,
    conf_thresh: float = 0.85,
    max_per_class: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select balanced high-confidence pseudo-labels from unlabeled segments."""
    if len(X_unlabeled) == 0:
        return np.empty((0, X_unlabeled.shape[1])), np.empty(0, dtype=int), np.empty(0)

    probs = teacher.predict_proba(X_unlabeled)
    classes = teacher.classes_
    best_idx = np.argmax(probs, axis=1)
    best_conf = probs[np.arange(len(probs)), best_idx]
    best_cls = classes[best_idx]

    selected_indices = []
    for cid in classes:
        cand = np.where((best_cls == cid) & (best_conf >= conf_thresh))[0]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(-best_conf[cand])]
        selected_indices.append(order[:max_per_class])

    if not selected_indices:
        return np.empty((0, X_unlabeled.shape[1])), np.empty(0, dtype=int), np.empty(0)

    keep = np.concatenate(selected_indices)
    return X_unlabeled[keep], best_cls[keep], best_conf[keep]


def export_active_sampling_candidates(
    kel_name: str,
    segs: np.ndarray,
    df_feat: pd.DataFrame,
    probs: np.ndarray,
    classes: np.ndarray,
    out_csv,
    top_n: int = 120,
    min_dist_px: float = 80.0,
) -> pd.DataFrame:
    """Export spatially diverse high-entropy superpixels for targeted labeling."""
    eps = 1e-12
    entropy = -np.sum(probs * np.log2(np.maximum(probs, eps)), axis=1) / np.log2(len(classes))
    best_idx = np.argmax(probs, axis=1)
    conf = probs[np.arange(len(probs)), best_idx]
    pred_cls = classes[best_idx]

    tbl = regionprops_table(segs, properties=("label", "centroid"))
    df_cen = pd.DataFrame({
        "seg_id": tbl["label"],
        "y_s": np.round(tbl["centroid-0"]).astype(int),
        "x_s": np.round(tbl["centroid-1"]).astype(int),
    })

    df_cand = pd.DataFrame({
        "kelurahan": kel_name,
        "seg_id": df_feat["seg_id"].values,
        "pred_class_id": pred_cls,
        "pred_class": [CLASS_META[int(c)][0] for c in pred_cls],
        "confidence": np.round(conf, 4),
        "entropy": np.round(entropy, 4),
    }).merge(df_cen, on="seg_id", how="left")

    df_cand = df_cand.sort_values("entropy", ascending=False).reset_index(drop=True)

    # Greedy spatial diversity filter so candidates span the whole kelurahan
    picked = []
    picked_xy = []
    min_d2 = min_dist_px ** 2
    for idx, r in df_cand.iterrows():
        xy = (float(r["x_s"]), float(r["y_s"]))
        if all((xy[0] - px) ** 2 + (xy[1] - py) ** 2 >= min_d2 for px, py in picked_xy):
            picked.append(idx)
            picked_xy.append(xy)
            if len(picked) >= top_n:
                break

    # Backfill if spatial constraint yields fewer than top_n
    if len(picked) < top_n:
        picked_set = set(picked)
        for idx in df_cand.index:
            if idx not in picked_set:
                picked.append(idx)
                if len(picked) >= top_n:
                    break

    cols = ["kelurahan", "seg_id", "x_s", "y_s", "pred_class", "confidence", "entropy"]
    df_out = df_cand.loc[picked, cols].reset_index(drop=True)
    df_out.to_csv(out_csv, index=False)
    return df_out


def main():
    t0 = time.time()
    out_dir = EXP_OUT_DIR / "exp3a_self_training"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_calib = load_calibration()
    df_gt = pd.read_csv(GT_CSV)

    kel_train = "Duri Selatan"
    gsd_train = float(df_calib.loc[df_calib["kelurahan"] == kel_train, "gsd_meter_per_pixel"].iloc[0])
    print(f"[Exp 3A] Extracting 47 features for {kel_train}...")
    rasters_ds = load_kelurahan_rasters(kel_train, gsd_train, SCALE)
    segs_ds = run_slic_segmentation(rasters_ds["rgb_smo"], rasters_ds["roi_s"], rasters_ds["gsd_s"])
    df_feat_ds = extract_47_features(rasters_ds, segs_ds)

    df_train, gt_meta = build_labeled_dataset(df_gt, {kel_train: segs_ds}, {kel_train: df_feat_ds})
    feature_cols = [c for c in df_train.columns if c not in ("kelurahan", "seg_id", "class_id", "class_name")]
    X = df_train[feature_cols].values
    y = df_train["class_id"].values

    labeled_seg_ids = set(df_train["seg_id"].astype(int).tolist())
    unlabeled_mask = ~df_feat_ds["seg_id"].isin(labeled_seg_ids)
    X_unlabeled = df_feat_ds.loc[unlabeled_mask, feature_cols].values
    print(f"[Exp 3A] Labeled segments: {len(X)} | Unlabeled pool in {kel_train}: {len(X_unlabeled)}")

    # Leakage-free 5-Fold CV Self-Training
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_oof = np.zeros_like(y)
    fold_acc, fold_f1, fold_pseudo_counts = [], [], []
    imp_accum = np.zeros(len(feature_cols), dtype=np.float64)

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
        teacher = make_rf()
        teacher.fit(X[tr_idx], y[tr_idx])

        X_ps, y_ps, _ = select_pseudo_labels(teacher, X_unlabeled, conf_thresh=0.85, max_per_class=80)
        fold_pseudo_counts.append(len(y_ps))

        if len(y_ps) > 0:
            X_aug = np.vstack([X[tr_idx], X_ps])
            y_aug = np.concatenate([y[tr_idx], y_ps])
            sw = np.concatenate([np.ones(len(tr_idx)), np.full(len(y_ps), 0.4)])
        else:
            X_aug = X[tr_idx]
            y_aug = y[tr_idx]
            sw = np.ones(len(tr_idx))

        student = make_rf()
        student.fit(X_aug, y_aug, sample_weight=sw)
        preds_va = student.predict(X[va_idx])
        y_oof[va_idx] = preds_va
        fold_acc.append(accuracy_score(y[va_idx], preds_va))
        fold_f1.append(f1_score(y[va_idx], preds_va, average="macro", zero_division=0))
        imp_accum += student.feature_importances_
        print(f"  Fold {fold_idx}: pseudo_added={len(y_ps):3d} | val_acc={fold_acc[-1]*100:.2f}% | val_macro_f1={fold_f1[-1]*100:.2f}%")

    # Final Teacher -> Student model on full Duri Selatan GT + Unlabeled pool
    final_teacher = make_rf()
    final_teacher.fit(X, y)
    X_ps_all, y_ps_all, _ = select_pseudo_labels(final_teacher, X_unlabeled, conf_thresh=0.85, max_per_class=80)
    final_student = make_rf()
    if len(y_ps_all) > 0:
        final_student.fit(
            np.vstack([X, X_ps_all]),
            np.concatenate([y, y_ps_all]),
            sample_weight=np.concatenate([np.ones(len(y)), np.full(len(y_ps_all), 0.4)]),
        )
    else:
        final_student.fit(X, y)

    summary = compute_oof_metrics_and_save(
        y=y,
        y_oof=y_oof,
        feature_cols=feature_cols,
        importances=final_student.feature_importances_,
        cv_acc_folds=np.array(fold_acc),
        cv_f1_folds=np.array(fold_f1),
        out_dir=out_dir,
        exp_name="Exp 3A: Self-Training Pseudo-Labeling (47 Features)",
        notes="Teacher-Student self-training (conf>=0.85, max 80/kelas, bobot 0.4) tanpa kebocoran validasi + active sampling ke Tanah Sereal.",
        extra_meta={
            "gt_meta": gt_meta,
            "avg_pseudo_per_fold": round(float(np.mean(fold_pseudo_counts)), 1),
            "final_pseudo_added": int(len(y_ps_all)),
        },
    )

    preds_ds = final_student.predict(df_feat_ds[feature_cols].values)
    df_comp_ds = render_material_map(
        rasters_ds["rgb_smo"],
        rasters_ds["roi_s"],
        segs_ds,
        df_feat_ds["seg_id"].values,
        preds_ds,
        out_dir / "Duri-Selatan_map.png",
        title="Exp 3A (Self-Training): Peta Material Duri Selatan",
    )
    df_comp_ds.to_csv(out_dir / "Duri-Selatan_composition.csv", index=False)

    # Cross-kelurahan inference + Active Sampling export on Tanah Sereal
    kel_target = "Tanah Sereal"
    gsd_ts = float(df_calib.loc[df_calib["kelurahan"] == kel_target, "gsd_meter_per_pixel"].iloc[0])
    print(f"[Exp 3A] Cross-kelurahan inference & active sampling on {kel_target} (GSD={gsd_ts*100:.2f} cm/px)...")
    rasters_ts = load_kelurahan_rasters(kel_target, gsd_ts, SCALE)
    segs_ts = run_slic_segmentation(rasters_ts["rgb_smo"], rasters_ts["roi_s"], rasters_ts["gsd_s"])
    df_feat_ts = extract_47_features(rasters_ts, segs_ts)
    probs_ts = final_student.predict_proba(df_feat_ts[feature_cols].values)
    preds_ts = final_student.classes_[np.argmax(probs_ts, axis=1)]

    df_comp_ts = render_material_map(
        rasters_ts["rgb_smo"],
        rasters_ts["roi_s"],
        segs_ts,
        df_feat_ts["seg_id"].values,
        preds_ts,
        out_dir / "Tanah-Sereal_map.png",
        title="Exp 3A (Cross-Kelurahan Test): Tanah Sereal (GSD 30.26 cm/px)",
    )
    df_comp_ts.to_csv(out_dir / "Tanah-Sereal_composition.csv", index=False)

    df_active = export_active_sampling_candidates(
        kel_name=kel_target,
        segs=segs_ts,
        df_feat=df_feat_ts,
        probs=probs_ts,
        classes=final_student.classes_,
        out_csv=out_dir / "active_sampling_candidates_Tanah-Sereal.csv",
        top_n=120,
    )

    summary["tanah_sereal_active_candidates"] = int(len(df_active))
    summary["runtime_sec"] = round(time.time() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[Exp 3A] 8-Class CV Acc: {summary['cv_acc_mean']*100:.2f}% | Macro F1: {summary['cv_macro_f1_mean']*100:.2f}%")
    print(f"[Exp 3A] Grouped 5-Class Acc: {summary['grouped_5_acc']*100:.2f}% | Macro F1: {summary['grouped_5_macro_f1']*100:.2f}%")
    print(f"[Exp 3A] Seng Karat F1: {summary['seng_karat_f1']:.4f} | Air F1: {summary['air_f1']:.4f}")
    print(f"[Exp 3A] Exported {len(df_active)} active sampling candidates for {kel_target}")
    print(f"[Exp 3A] Done in {summary['runtime_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
