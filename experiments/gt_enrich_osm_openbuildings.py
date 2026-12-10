"""Ground Truth Enrichment via OSM / Google Open Buildings on Exp 3C Segments.

Hybrid 3B + 3C pipeline:
1. Loads GCP JSON (`gt_pick_gcp.py`), builds pixel <-> WGS84 homography, and
   computes the geographic bounding box for Overpass API queries.
2. Rasterizes OSM vectors and/or Google Open Buildings WKT footprints onto 0.5x
   imagery and saves an alignment verification overlay PNG.
3. Segments imagery using Exp 3C (MBI-Guided Felzenszwalb) + 47 features, filters
   eroded weak labels using Teacher-RF agreement (disambiguating 4 roof materials),
   evaluates leakage-free 5-Fold CV (`Manual Only` vs `Manual + Filtered Weak`),
   and exports enriched GT CSVs with centroid `(x_s, y_s)` and `sample_weight`.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from skimage.measure import regionprops_table
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

from common_obia import (
    CLASS_META,
    EXP_OUT_DIR,
    GT_CSV,
    SCALE,
    build_labeled_dataset,
    load_calibration,
    load_kelurahan_rasters,
    make_rf,
)
from exp2_mbi_glcm_features import compute_mbi_msi, extract_47_features
from exp3b_osm_openbuildings_pseudolabel import (
    build_demo_structural_weak_masks,
    compute_segment_weak_categories,
    erode_weak_masks,
    fetch_osm_overpass,
    filter_weak_labels_with_teacher,
    load_open_buildings_csv,
    rasterize_osm_overpass,
)
from exp3c_sam_prompted_segmentation import run_classical_mbi_felzenszwalb
from gt_pick_gcp import compute_gcp_homography, save_gcp_json


def compute_roi_bbox_wgs84(
    H_ll_to_px: np.ndarray,
    roi_s: np.ndarray,
    pad_deg: float = 0.001,
) -> tuple[float, float, float, float]:
    """Project ROI bounding box corners to WGS84 (south, west, north, east)."""
    ys, xs = np.where(roi_s)
    if len(ys) == 0:
        Hs, Ws = roi_s.shape
        x1, y1, x2, y2 = 0.0, 0.0, float(Ws - 1), float(Hs - 1)
    else:
        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())

    H_px_to_ll = np.linalg.inv(H_ll_to_px)
    corners_px = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.float64)
    corners_ll = cv2.perspectiveTransform(corners_px, H_px_to_ll).reshape(-1, 2)
    lons, lats = corners_ll[:, 0], corners_ll[:, 1]
    return (
        float(lats.min() - pad_deg),
        float(lons.min() - pad_deg),
        float(lats.max() + pad_deg),
        float(lons.max() + pad_deg),
    )


def save_alignment_overlay(
    rgb_smo: np.ndarray,
    roi_s: np.ndarray,
    weak_masks: dict[str, np.ndarray],
    out_png: Path,
    title: str,
) -> None:
    """Save visual overlay of weak building contours + road/veg/water masks over RGB."""
    ov = rgb_smo.copy()

    # Tinted translucent overlays for road (cyan), veg (green), water (blue)
    tints = [
        ("road", np.array([0, 220, 255], dtype=np.float32), 0.45),
        ("veg", np.array([40, 210, 40], dtype=np.float32), 0.45),
        ("water", np.array([30, 100, 255], dtype=np.float32), 0.50),
    ]
    for key, col, alpha in tints:
        m = weak_masks.get(key)
        if m is not None and m.any():
            ov[m] = ((1.0 - alpha) * ov[m].astype(np.float32) + alpha * col).astype(np.uint8)

    # Crisp red contours for building footprints
    bmask = weak_masks.get("building")
    if bmask is not None and bmask.any():
        contours, _ = cv2.findContours(bmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, contours, -1, (255, 40, 40), thickness=2)

    ov[~roi_s] = (ov[~roi_s] * 0.25).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(ov)
    legend_items = [
        Patch(facecolor=(1.0, 0.16, 0.16), label="Building Contour (Weak)"),
        Patch(facecolor=(0.0, 0.86, 1.0), label="Road Mask (Weak)"),
        Patch(facecolor=(0.16, 0.82, 0.16), label="Vegetation Mask (Weak)"),
        Patch(facecolor=(0.12, 0.39, 1.0), label="Water Mask (Weak)"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8.5, framealpha=0.92, ncol=2)
    ax.set_title(title, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def create_selftest_gcp(out_path: Path, kel_name: str, shape_05x: tuple[int, int]) -> Path:
    """Create a deterministic synthetic 4-point GCP JSON for headless self-testing."""
    Ws, Hs = shape_05x
    gcps = [
        {"id": 1, "x_s": int(Ws * 0.15), "y_s": int(Hs * 0.15), "lat": -6.1460, "lon": 106.7980},
        {"id": 2, "x_s": int(Ws * 0.85), "y_s": int(Hs * 0.15), "lat": -6.1460, "lon": 106.8050},
        {"id": 3, "x_s": int(Ws * 0.85), "y_s": int(Hs * 0.85), "lat": -6.1520, "lon": 106.8050},
        {"id": 4, "x_s": int(Ws * 0.15), "y_s": int(Hs * 0.85), "lat": -6.1520, "lon": 106.7980},
    ]
    save_gcp_json(out_path, kel_name, (Ws, Hs), gcps)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Hybrid 3B+3C OSM/OpenBuildings GT Enrichment")
    parser.add_argument("--kelurahan", type=str, default="Duri Selatan")
    parser.add_argument("--gcp-json", type=Path, default=None)
    parser.add_argument("--osm-json", type=Path, default=None)
    parser.add_argument("--open-buildings-csv", type=Path, default=None)
    parser.add_argument("--fetch-osm", action="store_true", help="Fetch OSM data via Overpass API")
    parser.add_argument("--check-alignment-only", action="store_true", help="Save alignment PNG only and exit")
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--conf-thresh", type=float, default=0.70)
    parser.add_argument("--self-test", action="store_true", help="Run headless verification using synthetic GCP + structural weak masks")
    args = parser.parse_args()

    t0 = time.time()
    kel_name = args.kelurahan
    slug = kel_name.replace(" ", "-")
    out_dir = EXP_OUT_DIR / "enriched_gt"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_calib = load_calibration()
    match_calib = df_calib.loc[df_calib["kelurahan"] == kel_name, "gsd_meter_per_pixel"]
    if match_calib.empty:
        raise ValueError(f"Kelurahan '{kel_name}' tidak ditemukan di spatial_calibration.csv")
    gsd_m = float(match_calib.iloc[0])

    print(f"[Enrich GT] Loading rasters for {kel_name} (GSD={gsd_m*100:.2f} cm/px)...")
    rasters = load_kelurahan_rasters(kel_name, gsd_m, SCALE)
    Hs, Ws = rasters["rgb_smo"].shape[:2]

    gcp_path = args.gcp_json
    if args.self_test and gcp_path is None:
        gcp_path = out_dir / f"{slug}_selftest_gcp.json"
        create_selftest_gcp(gcp_path, kel_name, (Ws, Hs))
        print(f"[Enrich GT] Self-test synthetic GCP saved -> {gcp_path}")

    H_mat = None
    bbox_wgs84 = None
    if gcp_path is not None and gcp_path.exists():
        raw_gcp = json.loads(gcp_path.read_text(encoding="utf-8"))
        gcps = raw_gcp.get("gcps", raw_gcp) if isinstance(raw_gcp, dict) else raw_gcp
        H_mat, rmse_px, _ = compute_gcp_homography(gcps)
        if H_mat is None:
            raise RuntimeError(f"Gagal menghitung homography dari {gcp_path}")
        bbox_wgs84 = compute_roi_bbox_wgs84(H_mat, rasters["roi_s"])
        print(
            f"[Enrich GT] Homography OK ({len(gcps)} GCP, RMSE={rmse_px:.2f} px) | "
            f"WGS84 bbox: S={bbox_wgs84[0]:.5f}, W={bbox_wgs84[1]:.5f}, N={bbox_wgs84[2]:.5f}, E={bbox_wgs84[3]:.5f}"
        )

    osm_path = args.osm_json
    if args.fetch_osm:
        if bbox_wgs84 is None:
            raise RuntimeError("--fetch-osm membutuhkan --gcp-json yang valid untuk menghitung bounding box WGS84.")
        osm_path = osm_path or (out_dir / f"{slug}_osm.json")
        print(f"[Enrich GT] Fetching OSM Overpass data -> {osm_path}...")
        fetch_osm_overpass(bbox_wgs84, osm_path)

    # Build weak masks
    weak_masks = None
    source_parts = []
    if H_mat is not None and (osm_path is not None or args.open_buildings_csv is not None):
        if osm_path is not None:
            weak_masks = rasterize_osm_overpass(osm_path, H_mat, (Hs, Ws))
            source_parts.append("osm")
        else:
            weak_masks = {k: np.zeros((Hs, Ws), dtype=bool) for k in ("building", "road", "veg", "water")}

        if args.open_buildings_csv is not None:
            ob_mask = load_open_buildings_csv(args.open_buildings_csv, H_mat, (Hs, Ws))
            weak_masks["building"] = weak_masks["building"] | ob_mask
            source_parts.append("open_buildings")
        source_mode = "+".join(source_parts)
    else:
        if not args.self_test:
            print("[Enrich GT] File OSM/Open Buildings belum diberikan -> memakai masker struktural Tahap 06/07.")
        weak_masks = build_demo_structural_weak_masks(rasters)
        source_mode = "selftest_structural_weak" if args.self_test else "structural_weak_06_07"

    align_png = out_dir / f"{slug}_alignment_check.png"
    save_alignment_overlay(
        rasters["rgb_smo"],
        rasters["roi_s"],
        weak_masks,
        align_png,
        title=f"Alignment Check ({kel_name} | source={source_mode})",
    )
    print(f"[Enrich GT] Alignment overlay saved -> {align_png}")

    if args.check_alignment_only:
        print("[Enrich GT] --check-alignment-only aktif, selesai.")
        return

    # Exp 3C segmentation + 47 features
    print(f"[Enrich GT] Running Exp 3C MBI-Guided Felzenszwalb + 47 features for {kel_name}...")
    mbi_map, _ = compute_mbi_msi(rasters["rgb_smo"], rasters["gsd_s"])
    segs = run_classical_mbi_felzenszwalb(rasters["rgb_smo"], rasters["roi_s"], mbi_map, rasters["gsd_s"])
    df_feat = extract_47_features(rasters, segs)
    assert not df_feat.isna().any().any(), "NaN found in 47-feature matrix!"

    tbl_cen = regionprops_table(segs, properties=("label", "centroid"))
    df_cen = pd.DataFrame({
        "seg_id": tbl_cen["label"].astype(np.int64),
        "y_s": np.round(tbl_cen["centroid-0"]).astype(int),
        "x_s": np.round(tbl_cen["centroid-1"]).astype(int),
    })

    eroded = erode_weak_masks(weak_masks)
    weak_cat_all = compute_segment_weak_categories(
        segs, df_feat["seg_id"].values.astype(np.int64), eroded, min_cov=0.80
    )

    df_gt_all = pd.read_csv(GT_CSV)
    feature_cols = [c for c in df_feat.columns if c != "seg_id"]

    # Check if target kelurahan has manual GT
    has_local_gt = (df_gt_all["kelurahan"] == kel_name).any()
    report_lines = [
        f"Hybrid 3B + 3C GT Enrichment Report ({kel_name})",
        f"Weak Source Mode : {source_mode}",
        f"Segmented Objects: {len(df_feat)} (MBI-Guided Felzenszwalb, 47 features)",
        f"Conf Threshold   : {args.conf_thresh} | Max per class: {args.max_per_class}",
        "",
    ]

    if has_local_gt:
        df_train, gt_meta = build_labeled_dataset(df_gt_all, {kel_name: segs}, {kel_name: df_feat})
        X = df_train[feature_cols].values
        y = df_train["class_id"].values
        labeled_ids = set(df_train["seg_id"].astype(int).tolist())
        unlabeled_mask = ~df_feat["seg_id"].isin(labeled_ids).values
        X_unlabeled = df_feat.loc[unlabeled_mask, feature_cols].values
        weak_cat_unlabeled = weak_cat_all[unlabeled_mask]

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_oof_manual = np.zeros_like(y)
        y_oof_hybrid = np.zeros_like(y)
        acc_m, f1_m, acc_h, f1_h = [], [], [], []

        for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
            teacher = make_rf()
            teacher.fit(X[tr_idx], y[tr_idx])
            pred_m = teacher.predict(X[va_idx])
            y_oof_manual[va_idx] = pred_m
            acc_m.append(accuracy_score(y[va_idx], pred_m))
            f1_m.append(f1_score(y[va_idx], pred_m, average="macro", zero_division=0))

            X_wk, y_wk, st = filter_weak_labels_with_teacher(
                teacher, X_unlabeled, weak_cat_unlabeled, conf_thresh=args.conf_thresh, max_per_class=args.max_per_class
            )
            if len(y_wk) > 0:
                X_aug = np.vstack([X[tr_idx], X_wk])
                y_aug = np.concatenate([y[tr_idx], y_wk])
                sw = np.concatenate([np.ones(len(tr_idx)), np.full(len(y_wk), 0.4)])
            else:
                X_aug, y_aug, sw = X[tr_idx], y[tr_idx], np.ones(len(tr_idx))

            student = make_rf()
            student.fit(X_aug, y_aug, sample_weight=sw)
            pred_h = student.predict(X[va_idx])
            y_oof_hybrid[va_idx] = pred_h
            acc_h.append(accuracy_score(y[va_idx], pred_h))
            f1_h.append(f1_score(y[va_idx], pred_h, average="macro", zero_division=0))
            print(
                f"  Fold {fold_idx}: manual_acc={acc_m[-1]*100:.2f}% | "
                f"hybrid_acc={acc_h[-1]*100:.2f}% (weak_kept={st['accepted']})"
            )

        present_ids = sorted(np.unique(y).tolist())
        present_names = [CLASS_META[i][0] for i in present_ids]
        report_lines += [
            f"Manual-Only GT Segments      : {len(df_train)} (clicks={gt_meta['valid_clicks']})",
            f"Manual Only  5-Fold CV Acc   : {np.mean(acc_m)*100:.2f}% (+/- {np.std(acc_m)*100:.2f}%) | Macro F1: {np.mean(f1_m)*100:.2f}%",
            f"Hybrid 3B+3C 5-Fold CV Acc   : {np.mean(acc_h)*100:.2f}% (+/- {np.std(acc_h)*100:.2f}%) | Macro F1: {np.mean(f1_h)*100:.2f}%",
            "",
            "=== Classification Report: Manual Only (Exp 3C) ===",
            classification_report(y, y_oof_manual, labels=present_ids, target_names=present_names, zero_division=0),
            "=== Classification Report: Hybrid 3B+3C (Manual + Filtered Weak) ===",
            classification_report(y, y_oof_hybrid, labels=present_ids, target_names=present_names, zero_division=0),
        ]

        teacher_full = make_rf()
        teacher_full.fit(X, y)
    else:
        # Cross-kelurahan Teacher fit from existing manual GT (e.g., Duri Selatan)
        ref_kels = df_gt_all["kelurahan"].unique().tolist()
        segs_ref, feat_ref = {}, {}
        for rk in ref_kels:
            gsd_r = float(df_calib.loc[df_calib["kelurahan"] == rk, "gsd_meter_per_pixel"].iloc[0])
            rr = load_kelurahan_rasters(rk, gsd_r, SCALE)
            mr, _ = compute_mbi_msi(rr["rgb_smo"], rr["gsd_s"])
            sr = run_classical_mbi_felzenszwalb(rr["rgb_smo"], rr["roi_s"], mr, rr["gsd_s"])
            segs_ref[rk] = sr
            feat_ref[rk] = extract_47_features(rr, sr)
        df_train_ref, _ = build_labeled_dataset(df_gt_all, segs_ref, feat_ref)
        teacher_full = make_rf()
        teacher_full.fit(df_train_ref[feature_cols].values, df_train_ref["class_id"].values)
        unlabeled_mask = np.ones(len(df_feat), dtype=bool)
        X_unlabeled = df_feat[feature_cols].values
        weak_cat_unlabeled = weak_cat_all
        report_lines.append(f"Cross-kelurahan Teacher trained on {ref_kels} ({len(df_train_ref)} segments).")

    # Select final accepted weak GT segments with centroids for export
    unlabeled_df = df_feat.loc[unlabeled_mask].copy().reset_index(drop=True)
    probs = teacher_full.predict_proba(X_unlabeled)
    classes = teacher_full.classes_
    best_idx = np.argmax(probs, axis=1)
    best_conf = probs[np.arange(len(probs)), best_idx]
    best_cls = classes[best_idx]

    is_roof_pred = np.isin(best_cls, [1, 2, 3, 4])
    agree_env = (weak_cat_unlabeled == best_cls) & np.isin(weak_cat_unlabeled, [5, 6, 7])
    agree_roof = (weak_cat_unlabeled == 99) & is_roof_pred
    agreed = (agree_env | agree_roof) & (best_conf >= args.conf_thresh)

    kept_rows = []
    for cid in classes:
        cand = np.where(agreed & (best_cls == cid))[0]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(-best_conf[cand])][: args.max_per_class]
        for idx_c in order:
            kept_rows.append({
                "seg_id": int(unlabeled_df.loc[idx_c, "seg_id"]),
                "class_id": int(cid),
                "class_name": CLASS_META[int(cid)][0],
                "teacher_conf": round(float(best_conf[idx_c]), 4),
            })

    df_weak = pd.DataFrame(kept_rows)
    if not df_weak.empty:
        df_weak = df_weak.merge(df_cen, on="seg_id", how="left")
        df_weak["kelurahan"] = kel_name
        df_weak["source"] = source_mode
        df_weak["sample_weight"] = 0.4
        df_weak = df_weak[
            ["kelurahan", "seg_id", "x_s", "y_s", "class_id", "class_name", "teacher_conf", "source", "sample_weight"]
        ]
    else:
        df_weak = pd.DataFrame(
            columns=["kelurahan", "seg_id", "x_s", "y_s", "class_id", "class_name", "teacher_conf", "source", "sample_weight"]
        )

    weak_csv = out_dir / f"{slug}_weak_gt_points.csv"
    df_weak.to_csv(weak_csv, index=False)

    # Combined enriched GT CSV (manual + weak)
    df_man = df_gt_all.copy()
    df_man["source"] = "manual"
    df_man["sample_weight"] = 1.0
    df_weak_compat = df_weak[["kelurahan", "x_s", "y_s", "class_id", "class_name", "source", "sample_weight"]]
    df_enriched = pd.concat([df_man, df_weak_compat], ignore_index=True)
    assert not df_enriched.isna().any().any(), "NaN found in enriched GT CSV!"

    enriched_csv = out_dir / "enriched_ground_truth_samples.csv"
    df_enriched.to_csv(enriched_csv, index=False)

    report_lines += [
        f"Accepted Weak GT Segments    : {len(df_weak)}",
        "Weak GT per class:",
        df_weak["class_name"].value_counts().to_string() if not df_weak.empty else "(none)",
        f"Total Enriched GT Rows       : {len(df_enriched)} (manual={len(df_man)} + weak={len(df_weak_compat)})",
        f"Runtime                      : {round(time.time() - t0, 2)}s",
    ]
    report_path = out_dir / f"{slug}_eval_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"[Enrich GT] Weak GT saved     -> {weak_csv} ({len(df_weak)} rows)")
    print(f"[Enrich GT] Enriched GT saved -> {enriched_csv} ({len(df_enriched)} rows)")
    print(f"[Enrich GT] Eval report saved -> {report_path}")


if __name__ == "__main__":
    main()
