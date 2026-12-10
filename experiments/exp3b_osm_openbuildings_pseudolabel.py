"""Experiment 3B (Saran 3B): OSM / Google Open Buildings Weak-Label + Noise Filtering.

Implements:
1. Pure-Python OSM Overpass API fetcher (`building`, `highway`, `waterway`/`natural=water`,
   `landuse=forest/grass`).
2. Homography-based georeferencing (`cv2.findHomography`) from GCP JSON to map
   `(lon, lat)` OSM GeoJSON/JSON or Google Open Buildings CSV WKT polygons into
   working-scale image coordinates `(x_s, y_s)` without geopandas/rasterio.
3. Weak-label noise filtering (mask erosion + Teacher-RF agreement + roof-material
   disambiguation) inside leakage-free 5-Fold Stratified CV.
4. Default `--demo-structural-weak` mode when `--osm-json` / `--gcp-json` are omitted,
   deriving coarse weak masks from Stage 06/07 structural cues so the full
   noise-filtering & refinement pipeline runs end-to-end immediately.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
from skimage.measure import label, regionprops
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from common_obia import (
    EXP_OUT_DIR,
    GT_CSV,
    ROOF_CLASS_IDS,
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


OVERPASS_MIRRORS = [
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]


def fetch_osm_overpass(bbox: tuple[float, float, float, float], out_json: Path) -> dict:
    """Query Overpass API mirrors for buildings, roads, water, and vegetation inside bbox.

    bbox format: (south, west, north, east) in WGS84 degrees.
    """
    s, w, n, e = bbox
    query = f"""
    [out:json][timeout:60];
    (
      way["building"]({s},{w},{n},{e});
      way["highway"]({s},{w},{n},{e});
      way["waterway"]({s},{w},{n},{e});
      way["natural"="water"]({s},{w},{n},{e});
      way["landuse"~"forest|grass|park|recreation_ground"]({s},{w},{n},{e});
      way["leisure"="park"]({s},{w},{n},{e});
    );
    out body;
    >;
    out skel qt;
    """
    headers = {"User-Agent": "Tambora-FireRisk-Academic-PCD/1.0"}
    errors = []
    for url in OVERPASS_MIRRORS:
        try:
            resp = requests.post(url, data={"data": query}, headers=headers, timeout=90)
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise RuntimeError(f"Overpass error payload: {data['error']}")
            n_els = len(data.get("elements", []))
            if n_els == 0:
                raise RuntimeError("Overpass returned 0 elements")
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(data), encoding="utf-8")
            print(f"[Overpass] Berhasil mengunduh {n_els} elemen OSM dari {url}")
            return data
        except Exception as exc:
            msg = f"{url} -> {exc}"
            print(f"[Overpass] Mirror gagal: {msg}")
            errors.append(msg)

    raise RuntimeError("Semua mirror Overpass API gagal:\n  - " + "\n  - ".join(errors))


def load_gcp_transform(gcp_json: Path) -> np.ndarray:
    """Compute 3x3 homography mapping (lon, lat) -> working-scale image (x_s, y_s).

    Expected JSON format:
    {"gcps": [{"lon": 106.80..., "lat": -6.15..., "x_s": 123, "y_s": 456}, ...]}
    """
    raw = json.loads(gcp_json.read_text(encoding="utf-8"))
    gcps = raw["gcps"] if isinstance(raw, dict) else raw
    if len(gcps) < 4:
        raise ValueError("Minimal 4 titik GCP diperlukan untuk cv2.findHomography.")
    src_ll = np.array([[float(g["lon"]), float(g["lat"])] for g in gcps], dtype=np.float64)
    dst_xy = np.array([[float(g["x_s"]), float(g["y_s"])] for g in gcps], dtype=np.float64)
    H_mat, _ = cv2.findHomography(src_ll, dst_xy, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if H_mat is None:
        raise RuntimeError("cv2.findHomography gagal membentuk matriks transformasi.")
    return H_mat


def _project_lonlat(coords_ll: np.ndarray, H_mat: np.ndarray) -> np.ndarray:
    pts = coords_ll.reshape(-1, 1, 2).astype(np.float64)
    proj = cv2.perspectiveTransform(pts, H_mat).reshape(-1, 2)
    return np.round(proj).astype(np.int32)


def rasterize_osm_overpass(osm_json: Path, H_mat: np.ndarray, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Rasterize Overpass JSON elements into binary weak masks (Building, Road, Veg, Water)."""
    Hs, Ws = shape
    data = json.loads(osm_json.read_text(encoding="utf-8"))
    nodes = {}
    for el in data.get("elements", []):
        if el.get("type") == "node":
            nodes[el["id"]] = (float(el["lon"]), float(el["lat"]))

    masks = {
        "building": np.zeros((Hs, Ws), dtype=np.uint8),
        "road": np.zeros((Hs, Ws), dtype=np.uint8),
        "veg": np.zeros((Hs, Ws), dtype=np.uint8),
        "water": np.zeros((Hs, Ws), dtype=np.uint8),
    }

    for el in data.get("elements", []):
        if el.get("type") != "way":
            continue
        tags = el.get("tags", {})
        pts_ll = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
        if len(pts_ll) < 2:
            continue
        pts_px = _project_lonlat(np.array(pts_ll, dtype=np.float64), H_mat)

        if "building" in tags and len(pts_px) >= 3:
            cv2.fillPoly(masks["building"], [pts_px], 1)
        elif "highway" in tags:
            cv2.polylines(masks["road"], [pts_px], isClosed=False, color=1, thickness=8)
        elif "waterway" in tags or tags.get("natural") == "water":
            if len(pts_px) >= 3 and np.array_equal(pts_px[0], pts_px[-1]):
                cv2.fillPoly(masks["water"], [pts_px], 1)
            else:
                cv2.polylines(masks["water"], [pts_px], isClosed=False, color=1, thickness=10)
        elif tags.get("landuse") in {"forest", "grass", "park", "recreation_ground"} or tags.get("leisure") == "park":
            if len(pts_px) >= 3:
                cv2.fillPoly(masks["veg"], [pts_px], 1)

    return {k: (v > 0) for k, v in masks.items()}


_WKT_POLY_RE = re.compile(r"POLYGON\s*\(\(([^)]+)\)\)", re.IGNORECASE)


def load_open_buildings_csv(
    csv_path: Path,
    H_mat: np.ndarray,
    shape: tuple[int, int],
    min_conf: float = 0.75,
) -> np.ndarray:
    """Rasterize Google Open Buildings CSV WKT POLYGON footprints without shapely."""
    Hs, Ws = shape
    bmask = np.zeros((Hs, Ws), dtype=np.uint8)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            conf = float(row.get("confidence", 1.0))
            if conf < min_conf:
                continue
            geom = row.get("geometry", "")
            m = _WKT_POLY_RE.search(geom)
            if not m:
                continue
            pairs = []
            for token in m.group(1).split(","):
                parts = token.strip().split()
                if len(parts) >= 2:
                    pairs.append((float(parts[0]), float(parts[1])))
            if len(pairs) < 3:
                continue
            pts_px = _project_lonlat(np.array(pairs, dtype=np.float64), H_mat)
            cv2.fillPoly(bmask, [pts_px], 1)
    return bmask > 0


def build_demo_structural_weak_masks(rasters: dict) -> dict[str, np.ndarray]:
    """Derive coarse Stage 06/07 rule-based masks as demo weak labels (no GCP required)."""
    rgb_roi_s = rasters["rgb_roi_s"]
    rgb_smo = rasters["rgb_smo"]
    roi_s = rasters["roi_s"]
    bh = rasters["bh"]
    road_map = rasters["road_map"]
    gsd_s = rasters["gsd_s"]
    px_area_s = gsd_s ** 2

    gray_roi_s = cv2.cvtColor(rgb_roi_s, cv2.COLOR_RGB2GRAY)
    gray_smo = cv2.cvtColor(rgb_smo, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv_s = cv2.cvtColor(rgb_roi_s, cv2.COLOR_RGB2HSV)
    lab_smo = cv2.cvtColor(rgb_smo, cv2.COLOR_RGB2LAB).astype(np.float32)

    Rf, Gf, Bf = [rgb_roi_s[..., i].astype(np.float32) / 255.0 for i in range(3)]
    exg_s = 2.0 * Gf - Rf - Bf

    veg_s = roi_s & (exg_s > 0.035) & (hsv_s[..., 0] >= 25) & (hsv_s[..., 0] <= 95) & (hsv_s[..., 1] > 30)
    veg_s = cv2.morphologyEx(veg_s.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

    road_s = roi_s & ~veg_s & (road_map > 0.5)

    mean_s = cv2.blur(gray_smo, (7, 7))
    std_s = np.sqrt(np.maximum(cv2.blur(gray_smo * gray_smo, (7, 7)) - mean_s ** 2, 0))
    water_cand = roi_s & ~veg_s & ~road_s & (std_s < 10.5) & (lab_smo[..., 0] < 115.0) & (exg_s <= 0.02)
    water_cc = label(water_cand)
    min_water_px = 250.0 / px_area_s
    valid_w = [rp.label for rp in regionprops(water_cc) if rp.area >= min_water_px]
    water_s = np.isin(water_cc, valid_w)

    otsu_t, _ = cv2.threshold(gray_roi_s[roi_s].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark_vals = gray_roi_s[roi_s & (gray_roi_s < otsu_t)]
    otsu_shad, _ = cv2.threshold(dark_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bh_thr = float(np.percentile(bh[roi_s], 75)) if roi_s.sum() > 0 else 25.0
    shad_s = roi_s & ~veg_s & ~water_s & ~road_s & ((gray_roi_s <= otsu_shad) | (bh >= bh_thr))

    bldg_s = roi_s & ~veg_s & ~water_s & ~road_s & ~shad_s
    bldg_s = cv2.morphologyEx(bldg_s.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

    return {"building": bldg_s, "road": road_s, "veg": veg_s, "water": water_s}


def erode_weak_masks(masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Erode weak polygon masks to discard misaligned edges (DLR label-noise mitigation)."""
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    return {
        "building": cv2.erode(masks["building"].astype(np.uint8), k5) > 0,
        "road": cv2.erode(masks["road"].astype(np.uint8), k3) > 0,
        "veg": cv2.erode(masks["veg"].astype(np.uint8), k3) > 0,
        "water": cv2.erode(masks["water"].astype(np.uint8), k5) > 0,
    }


def compute_segment_weak_categories(
    segs: np.ndarray,
    valid_ids: np.ndarray,
    eroded_masks: dict[str, np.ndarray],
    min_cov: float = 0.80,
) -> np.ndarray:
    """Assign weak category per segment: 0=none, 99=generic_building, 5=road, 6=veg, 7=water."""
    flat_seg = segs.ravel()
    max_id = int(flat_seg.max())
    cnt = np.maximum(np.bincount(flat_seg, minlength=max_id + 1).astype(np.float32), 1.0)

    def cov(mask: np.ndarray) -> np.ndarray:
        s = np.bincount(flat_seg, weights=mask.ravel().astype(np.float32), minlength=max_id + 1)
        return s[valid_ids] / cnt[valid_ids]

    cov_b = cov(eroded_masks["building"])
    cov_r = cov(eroded_masks["road"])
    cov_v = cov(eroded_masks["veg"])
    cov_w = cov(eroded_masks["water"])

    weak_cat = np.zeros(len(valid_ids), dtype=np.int32)
    # Priority: water > road > veg > building
    weak_cat[cov_b >= min_cov] = 99
    weak_cat[cov_v >= min_cov] = 6
    weak_cat[cov_r >= min_cov] = 5
    weak_cat[cov_w >= min_cov] = 7
    return weak_cat


def filter_weak_labels_with_teacher(
    teacher,
    X_unlabeled: np.ndarray,
    weak_cat_unlabeled: np.ndarray,
    conf_thresh: float = 0.70,
    max_per_class: int = 80,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Accept weak labels only where Teacher agrees, disambiguating 4 roof materials."""
    if len(X_unlabeled) == 0:
        return np.empty((0, X_unlabeled.shape[1])), np.empty(0, dtype=int), {"raw_weak": 0, "accepted": 0}

    probs = teacher.predict_proba(X_unlabeled)
    classes = teacher.classes_
    best_idx = np.argmax(probs, axis=1)
    best_conf = probs[np.arange(len(probs)), best_idx]
    best_cls = classes[best_idx]

    is_roof_pred = np.isin(best_cls, list(ROOF_CLASS_IDS))
    agree_env = (weak_cat_unlabeled == best_cls) & np.isin(weak_cat_unlabeled, [5, 6, 7])
    agree_roof = (weak_cat_unlabeled == 99) & is_roof_pred
    agreed = (agree_env | agree_roof) & (best_conf >= conf_thresh)

    selected = []
    for cid in classes:
        cand = np.where(agreed & (best_cls == cid))[0]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(-best_conf[cand])]
        selected.append(order[:max_per_class])

    stats = {
        "raw_weak_candidates": int((weak_cat_unlabeled > 0).sum()),
        "agreed_before_cap": int(agreed.sum()),
    }
    if not selected:
        stats["accepted"] = 0
        return np.empty((0, X_unlabeled.shape[1])), np.empty(0, dtype=int), stats

    keep = np.concatenate(selected)
    stats["accepted"] = int(len(keep))
    return X_unlabeled[keep], best_cls[keep], stats


def main():
    parser = argparse.ArgumentParser(description="Exp 3B: OSM / Open Buildings Weak-Labeling")
    parser.add_argument("--osm-json", type=Path, default=None, help="Path to OSM Overpass JSON")
    parser.add_argument("--open-buildings-csv", type=Path, default=None, help="Path to Google Open Buildings CSV")
    parser.add_argument("--gcp-json", type=Path, default=None, help="Path to GCP JSON for lon/lat->pixel homography")
    parser.add_argument("--demo-structural-weak", action="store_true", help="Use Stage 06/07 masks as demo weak labels")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = EXP_OUT_DIR / "exp3b_osm_weaklabel"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_calib = load_calibration()
    df_gt = pd.read_csv(GT_CSV)
    kel_name = "Duri Selatan"
    gsd_m = float(df_calib.loc[df_calib["kelurahan"] == kel_name, "gsd_meter_per_pixel"].iloc[0])

    print(f"[Exp 3B] Loading rasters, SLIC & 47 features for {kel_name}...")
    rasters = load_kelurahan_rasters(kel_name, gsd_m, SCALE)
    segs = run_slic_segmentation(rasters["rgb_smo"], rasters["roi_s"], rasters["gsd_s"])
    df_feat = extract_47_features(rasters, segs)

    Hs, Ws = rasters["rgb_smo"].shape[:2]
    if args.gcp_json and (args.osm_json or args.open_buildings_csv):
        H_mat = load_gcp_transform(args.gcp_json)
        if args.osm_json:
            weak_masks = rasterize_osm_overpass(args.osm_json, H_mat, (Hs, Ws))
            source_mode = "osm_overpass_gcp"
        else:
            weak_masks = {
                "building": load_open_buildings_csv(args.open_buildings_csv, H_mat, (Hs, Ws)),
                "road": np.zeros((Hs, Ws), dtype=bool),
                "veg": np.zeros((Hs, Ws), dtype=bool),
                "water": np.zeros((Hs, Ws), dtype=bool),
            }
            source_mode = "google_open_buildings_gcp"
        if args.open_buildings_csv and args.osm_json:
            ob_mask = load_open_buildings_csv(args.open_buildings_csv, H_mat, (Hs, Ws))
            weak_masks["building"] = weak_masks["building"] | ob_mask
            source_mode = "osm_plus_open_buildings_gcp"
    else:
        print("[Exp 3B] --osm-json / --gcp-json tidak diberikan -> menjalankan mode --demo-structural-weak (masker kasar Tahap 06/07).")
        weak_masks = build_demo_structural_weak_masks(rasters)
        source_mode = "demo_structural_weak_06_07"

    eroded_masks = erode_weak_masks(weak_masks)
    weak_cat_all = compute_segment_weak_categories(
        segs, df_feat["seg_id"].values.astype(np.int64), eroded_masks, min_cov=0.80
    )

    df_train, gt_meta = build_labeled_dataset(df_gt, {kel_name: segs}, {kel_name: df_feat})
    feature_cols = [c for c in df_train.columns if c not in ("kelurahan", "seg_id", "class_id", "class_name")]
    X = df_train[feature_cols].values
    y = df_train["class_id"].values

    labeled_seg_ids = set(df_train["seg_id"].astype(int).tolist())
    unlabeled_mask = ~df_feat["seg_id"].isin(labeled_seg_ids).values
    X_unlabeled = df_feat.loc[unlabeled_mask, feature_cols].values
    weak_cat_unlabeled = weak_cat_all[unlabeled_mask]
    print(
        f"[Exp 3B] Unlabeled pool: {len(X_unlabeled)} | Raw eroded weak segments (>=80% cov): "
        f"{int((weak_cat_unlabeled > 0).sum())}"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_oof = np.zeros_like(y)
    fold_acc, fold_f1, fold_stats = [], [], []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
        teacher = make_rf()
        teacher.fit(X[tr_idx], y[tr_idx])

        X_wk, y_wk, st = filter_weak_labels_with_teacher(
            teacher, X_unlabeled, weak_cat_unlabeled, conf_thresh=0.70, max_per_class=80
        )
        fold_stats.append(st)

        if len(y_wk) > 0:
            X_aug = np.vstack([X[tr_idx], X_wk])
            y_aug = np.concatenate([y[tr_idx], y_wk])
            sw = np.concatenate([np.ones(len(tr_idx)), np.full(len(y_wk), 0.4)])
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
        print(
            f"  Fold {fold_idx}: weak_agreed={st['agreed_before_cap']} -> kept={st['accepted']} | "
            f"val_acc={fold_acc[-1]*100:.2f}% | val_macro_f1={fold_f1[-1]*100:.2f}%"
        )

    final_teacher = make_rf()
    final_teacher.fit(X, y)
    X_wk_all, y_wk_all, st_all = filter_weak_labels_with_teacher(
        final_teacher, X_unlabeled, weak_cat_unlabeled, conf_thresh=0.70, max_per_class=80
    )
    final_student = make_rf()
    if len(y_wk_all) > 0:
        final_student.fit(
            np.vstack([X, X_wk_all]),
            np.concatenate([y, y_wk_all]),
            sample_weight=np.concatenate([np.ones(len(y)), np.full(len(y_wk_all), 0.4)]),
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
        exp_name="Exp 3B: Weak-Label Filtering & Material Refinement (47 Features)",
        notes=f"Mode={source_mode}. Erosi masker lemah + filter persetujuan Teacher RF (conf>=0.70) untuk disambiguasi 4 material atap.",
        extra_meta={
            "gt_meta": gt_meta,
            "weak_source_mode": source_mode,
            "final_weak_stats": st_all,
            "avg_weak_kept_per_fold": round(float(np.mean([s["accepted"] for s in fold_stats])), 1),
        },
    )

    summary["runtime_sec"] = round(time.time() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    preds_all = final_student.predict(df_feat[feature_cols].values)
    df_comp = render_material_map(
        rasters["rgb_smo"],
        rasters["roi_s"],
        segs,
        df_feat["seg_id"].values,
        preds_all,
        out_dir / "Duri-Selatan_map.png",
        title=f"Exp 3B ({source_mode}): Peta Material Duri Selatan",
    )
    df_comp.to_csv(out_dir / "Duri-Selatan_composition.csv", index=False)

    print(f"[Exp 3B] 8-Class CV Acc: {summary['cv_acc_mean']*100:.2f}% | Macro F1: {summary['cv_macro_f1_mean']*100:.2f}%")
    print(f"[Exp 3B] Grouped 5-Class Acc: {summary['grouped_5_acc']*100:.2f}% | Macro F1: {summary['grouped_5_macro_f1']*100:.2f}%")
    print(f"[Exp 3B] Seng Karat F1: {summary['seng_karat_f1']:.4f} | Air F1: {summary['air_f1']:.4f}")
    print(f"[Exp 3B] Done in {summary['runtime_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
