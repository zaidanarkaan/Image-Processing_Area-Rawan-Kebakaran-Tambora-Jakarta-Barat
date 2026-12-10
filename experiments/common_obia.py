"""Shared OBIA + Random Forest utilities for standalone experiments.

Matches the baseline 38-feature SLIC + Random Forest pipeline from
08_building_detection_and_identification.ipynb so experiments exp1..exp3c
can be evaluated apples-to-apples without modifying existing notebooks.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops_table
from skimage.segmentation import slic
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

BASE_DIR = Path(__file__).resolve().parent.parent
ROI_DIR = BASE_DIR / "results" / "02_ROI"
SPATIAL_DIR = BASE_DIR / "results" / "03_spatial_preparation"
ENHANCED_DIR = BASE_DIR / "results" / "05_enhanced"
STRUCT_DIR = BASE_DIR / "results" / "06_structural_features"
GT_CSV = BASE_DIR / "results" / "08_ml_object_detection" / "ground_truth_samples.csv"
EXP_OUT_DIR = BASE_DIR / "results" / "experiments"

SCALE = 0.5

CLASS_META = {
    1: ("Atap_Genteng", (230, 110, 40)),
    2: ("Atap_Seng_Cerah", (245, 245, 245)),
    3: ("Atap_Seng_Karat", (150, 80, 30)),
    4: ("Atap_Asbes_Beton", (165, 165, 165)),
    5: ("Jalan", (0, 130, 255)),
    6: ("Pohon_Vegetasi", (40, 190, 40)),
    7: ("Air", (0, 210, 220)),
    8: ("Bayangan_Gang", (60, 40, 80)),
}

ROOF_CLASS_IDS = {1, 2, 3, 4}

GROUPED_5_META = {
    1: "Bangunan_Atap",
    5: "Jalan",
    6: "Pohon_Vegetasi",
    7: "Air",
    8: "Bayangan_Gang",
}


def load_calibration() -> pd.DataFrame:
    """Load per-kelurahan spatial calibration table from Stage 03."""
    return pd.read_csv(SPATIAL_DIR / "spatial_calibration.csv")


def find_roi_and_mask(kel_name: str):
    """Locate Stage 02 ROI image and binary mask supporting space/hyphen names."""
    for pat in (kel_name.replace(" ", "-"), kel_name, kel_name.replace("-", " ")):
        rf = ROI_DIR / f"{pat}_ROI.jpg"
        mf = ROI_DIR / f"{pat}_mask.png"
        if rf.exists() and mf.exists():
            return rf, mf
    return None, None


def load_kelurahan_rasters(kel_name: str, gsd_m: float, scale: float = SCALE) -> dict:
    """Load Stage 02/05/06 rasters resized to the working scale."""
    slug = kel_name.replace(" ", "-")
    enh_path = ENHANCED_DIR / f"{slug}_enhanced.jpg"
    smo_path = STRUCT_DIR / f"{slug}_bilateral_smooth.png"
    bh_path = STRUCT_DIR / f"{slug}_blackhat_valley.npy"
    sat_path = STRUCT_DIR / f"{slug}_sato_tubeness.npy"
    rd_path = STRUCT_DIR / f"{slug}_road_tubeness.npy"
    roi_path, msk_path = find_roi_and_mask(kel_name)

    if not (roi_path and msk_path):
        raise FileNotFoundError(f"File ROI/mask tidak ditemukan untuk {kel_name}")

    bgr_roi = cv2.imread(str(roi_path), cv2.IMREAD_COLOR)
    bgr_enh = cv2.imread(str(enh_path), cv2.IMREAD_COLOR)
    bgr_smo = cv2.imread(str(smo_path), cv2.IMREAD_COLOR)
    mask_raw = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
    if bgr_roi is None or bgr_enh is None or bgr_smo is None or mask_raw is None:
        raise FileNotFoundError(f"Input citra/fitur tidak lengkap untuk {kel_name}")

    Hs, Ws = bgr_smo.shape[:2]
    gsd_s = gsd_m / scale
    roi_s = cv2.resize((mask_raw > 0).astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
    bgr_enh_s = cv2.resize(bgr_enh, (Ws, Hs), interpolation=cv2.INTER_AREA)
    rgb_roi_s = cv2.cvtColor(cv2.resize(bgr_roi, (Ws, Hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    rgb_smo = cv2.cvtColor(bgr_smo, cv2.COLOR_BGR2RGB)

    bh = np.load(bh_path).astype(np.float32)
    sato_map = np.load(sat_path).astype(np.float32)
    road_map = np.load(rd_path).astype(np.float32)

    return {
        "kelurahan": kel_name,
        "slug": slug,
        "rgb_smo": rgb_smo,
        "rgb_roi_s": rgb_roi_s,
        "bgr_enh_s": bgr_enh_s,
        "roi_s": roi_s,
        "bh": bh,
        "sato_map": sato_map,
        "road_map": road_map,
        "gsd_m": float(gsd_m),
        "gsd_s": float(gsd_s),
    }


def run_slic_segmentation(rgb_smo: np.ndarray, roi_s: np.ndarray, gsd_s: float) -> np.ndarray:
    """Run SLIC superpixel segmentation matching notebook 08."""
    n_seg = int(np.clip((roi_s.sum() * (gsd_s ** 2)) / 25.0, 1200, 15000))
    segs = slic(
        rgb_smo,
        n_segments=n_seg,
        compactness=14.0,
        sigma=0.5,
        max_num_iter=5,
        enforce_connectivity=False,
        start_label=1,
        channel_axis=-1,
    )
    segs[~roi_s] = 0
    return segs


def extract_baseline_38_features(rasters: dict, segs: np.ndarray) -> pd.DataFrame:
    """Extract the exact 38 baseline features per segment (02+05+06+shape)."""
    rgb_smo = rasters["rgb_smo"]
    rgb_roi_s = rasters["rgb_roi_s"]
    bgr_enh_s = rasters["bgr_enh_s"]
    bh = rasters["bh"]
    sato_map = rasters["sato_map"]
    road_map = rasters["road_map"]
    gsd_s = rasters["gsd_s"]
    Hs, Ws = rgb_smo.shape[:2]

    lab = cv2.cvtColor(rgb_smo, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb_smo, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab_raw = cv2.cvtColor(rgb_roi_s, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv_raw = cv2.cvtColor(rgb_roi_s, cv2.COLOR_RGB2HSV).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    chroma_raw = np.hypot(lab_raw[..., 1] - 128.0, lab_raw[..., 2] - 128.0)

    h_rad = hsv[..., 0] * (2.0 * np.pi / 180.0)
    h_sin = np.sin(h_rad)
    h_cos = np.cos(h_rad)

    Rf, Gf, Bf = [rgb_smo[..., i].astype(np.float32) / 255.0 for i in range(3)]
    eps = 1e-5
    exg = 2.0 * Gf - Rf - Bf
    vari = np.clip((Gf - Rf) / (Gf + Rf - Bf + eps), -3.0, 3.0)
    ngrdi = (Gf - Rf) / (Gf + Rf + eps)
    gli = (2.0 * Gf - Rf - Bf) / (2.0 * Gf + Rf + Bf + eps)
    red_rb = (Rf - Bf) / (Rf + Bf + eps)
    red_rg = (Rf - Gf) / (Rf + Gf + eps)

    gray_enh = cv2.cvtColor(bgr_enh_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_g = cv2.blur(gray_enh, (5, 5))
    std_enh = np.sqrt(np.maximum(cv2.blur(gray_enh * gray_enh, (5, 5)) - mean_g ** 2, 0))
    lap_enh = np.abs(cv2.Laplacian(gray_enh, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(gray_enh, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_enh, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    k_ctx = max(15, int(round(15.0 / gsd_s)) | 1)
    L_local_bg = cv2.blur(lab[..., 0], (k_ctx, k_ctx))
    L_rel_15m = lab[..., 0] - L_local_bg
    chroma_rel_15m = chroma - cv2.blur(chroma, (k_ctx, k_ctx))
    road_bin = road_map > 0.5
    if road_bin.any():
        road_dist_m = (ndi.distance_transform_edt(~road_bin) * gsd_s).astype(np.float32)
    else:
        road_dist_m = np.full((Hs, Ws), 100.0, dtype=np.float32)

    flat_seg = segs.ravel()
    max_id = int(flat_seg.max())
    cnt = np.bincount(flat_seg, minlength=max_id + 1).astype(np.float32)
    valid_ids = np.where(cnt > 0)[0]
    valid_ids = valid_ids[valid_ids > 0]

    def seg_mean(arr: np.ndarray) -> np.ndarray:
        s = np.bincount(flat_seg, weights=arr.ravel(), minlength=max_id + 1)
        return s[valid_ids] / np.maximum(cnt[valid_ids], 1.0)

    def seg_std(arr: np.ndarray, m: np.ndarray = None) -> np.ndarray:
        if m is None:
            m = seg_mean(arr)
        return np.sqrt(np.maximum(seg_mean(arr * arr) - m * m, 0.0))

    L_m, a_m, b_m = seg_mean(lab[..., 0]), seg_mean(lab[..., 1]), seg_mean(lab[..., 2])

    df_feat = pd.DataFrame({
        "seg_id": valid_ids,
        "L_mean": L_m,
        "L_std": seg_std(lab[..., 0], L_m),
        "a_mean": a_m,
        "a_std": seg_std(lab[..., 1], a_m),
        "b_mean": b_m,
        "b_std": seg_std(lab[..., 2], b_m),
        "chroma_mean": seg_mean(chroma),
        "H_sin_mean": seg_mean(h_sin),
        "H_cos_mean": seg_mean(h_cos),
        "S_mean": seg_mean(hsv[..., 1]),
        "S_std": seg_std(hsv[..., 1]),
        "V_mean": seg_mean(hsv[..., 2]),
        "L_raw_mean": seg_mean(lab_raw[..., 0]),
        "L_raw_std": seg_std(lab_raw[..., 0]),
        "a_raw_mean": seg_mean(lab_raw[..., 1]),
        "b_raw_mean": seg_mean(lab_raw[..., 2]),
        "chroma_raw_mean": seg_mean(chroma_raw),
        "S_raw_mean": seg_mean(hsv_raw[..., 1]),
        "V_raw_mean": seg_mean(hsv_raw[..., 2]),
        "exg_mean": seg_mean(exg),
        "vari_mean": seg_mean(vari),
        "ngrdi_mean": seg_mean(ngrdi),
        "gli_mean": seg_mean(gli),
        "red_rb_mean": seg_mean(red_rb),
        "red_rg_mean": seg_mean(red_rg),
        "tex_std_mean": seg_mean(std_enh),
        "tex_lap_mean": seg_mean(lap_enh),
        "tex_grad_mean": seg_mean(grad_mag),
        "bh_mean": seg_mean(bh),
        "sato_mean": seg_mean(sato_map),
        "road_prob_mean": seg_mean(road_map),
        "L_rel_15m": seg_mean(L_rel_15m),
        "chroma_rel_15m": seg_mean(chroma_rel_15m),
        "road_dist_m": seg_mean(road_dist_m),
        "area_m2": cnt[valid_ids] * (gsd_s ** 2),
    })

    tbl = regionprops_table(
        segs,
        properties=("label", "solidity", "eccentricity", "axis_major_length", "axis_minor_length"),
    )
    df_shape = pd.DataFrame({
        "seg_id": tbl["label"],
        "solidity": tbl["solidity"],
        "eccentricity": tbl["eccentricity"],
        "aspect_ratio": tbl["axis_major_length"] / np.maximum(tbl["axis_minor_length"], 1.0),
    })
    df_feat = df_feat.merge(df_shape, on="seg_id", how="left")
    df_feat = df_feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df_feat


def build_labeled_dataset(
    df_gt: pd.DataFrame,
    segs_by_kel: dict,
    feat_by_kel: dict,
) -> tuple[pd.DataFrame, dict]:
    """Map GT clicks to segments via majority voting and deterministic ordering."""
    train_rows = []
    for kel_gt, sub_gt in df_gt.groupby("kelurahan"):
        if kel_gt not in segs_by_kel:
            continue
        segs = segs_by_kel[kel_gt]
        df_f = feat_by_kel[kel_gt]
        seg_lookup = df_f.set_index("seg_id")
        Hs, Ws = segs.shape[:2]
        for _, r in sub_gt.iterrows():
            x, y = int(r["x_s"]), int(r["y_s"])
            if 0 <= x < Ws and 0 <= y < Hs:
                sid = int(segs[y, x])
                if sid > 0 and sid in seg_lookup.index:
                    feat_row = seg_lookup.loc[sid].to_dict()
                    feat_row["kelurahan"] = kel_gt
                    feat_row["seg_id"] = sid
                    feat_row["class_id"] = int(r["class_id"])
                    feat_row["class_name"] = r["class_name"]
                    train_rows.append(feat_row)

    df_raw = pd.DataFrame(train_rows)
    conflict_cnt = int((df_raw.groupby(["kelurahan", "seg_id"])["class_id"].nunique() > 1).sum())
    maj_labels = (
        df_raw.groupby(["kelurahan", "seg_id"])["class_id"]
        .agg(lambda s: int(s.value_counts().index[0]))
        .reset_index()
    )
    maj_labels["class_name"] = maj_labels["class_id"].map(lambda cid: CLASS_META[cid][0])
    df_feat_unique = (
        df_raw.drop(columns=["class_id", "class_name"])
        .drop_duplicates(subset=["kelurahan", "seg_id"])
    )
    df_train = df_feat_unique.merge(maj_labels, on=["kelurahan", "seg_id"], how="inner")
    df_train = df_train.sort_values(["kelurahan", "seg_id"]).reset_index(drop=True)

    meta = {
        "valid_clicks": int(len(df_raw)),
        "unique_segments": int(len(df_train)),
        "conflict_segments": conflict_cnt,
        "class_counts": {str(k): int(v) for k, v in df_train["class_name"].value_counts().items()},
    }
    return df_train, meta


def make_rf() -> RandomForestClassifier:
    """Create standard RandomForestClassifier matching notebook 08."""
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def map_to_grouped_5(y_arr: np.ndarray) -> np.ndarray:
    """Map 8 classes into 5 coarse classes (all 4 roof materials -> 1 Bangunan_Atap)."""
    return np.where(np.isin(y_arr, [1, 2, 3, 4]), 1, y_arr)


def compute_oof_metrics_and_save(
    y: np.ndarray,
    y_oof: np.ndarray,
    feature_cols: list[str],
    importances: np.ndarray,
    cv_acc_folds: np.ndarray,
    cv_f1_folds: np.ndarray,
    out_dir: Path,
    exp_name: str,
    notes: str = "",
    extra_meta: dict | None = None,
) -> dict:
    """Save 8-class + 5-class diagnostic reports, plots, and JSON summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    present_ids = sorted(np.unique(y).tolist())
    present_names = [CLASS_META[i][0] for i in present_ids]

    rep_dict = classification_report(
        y, y_oof, labels=present_ids, target_names=present_names, output_dict=True, zero_division=0
    )
    rep_txt = classification_report(
        y, y_oof, labels=present_ids, target_names=present_names, zero_division=0
    )

    # Secondary 5-class diagnostic on exact same OOF predictions
    y_g5 = map_to_grouped_5(y)
    y_oof_g5 = map_to_grouped_5(y_oof)
    g5_ids = sorted(np.unique(y_g5).tolist())
    g5_names = [GROUPED_5_META[i] for i in g5_ids]
    g5_acc = float(accuracy_score(y_g5, y_oof_g5))
    g5_f1 = float(f1_score(y_g5, y_oof_g5, average="macro", zero_division=0))
    g5_rep = classification_report(
        y_g5, y_oof_g5, labels=g5_ids, target_names=g5_names, zero_division=0
    )

    acc_mean = float(cv_acc_folds.mean()) if cv_acc_folds is not None else float(accuracy_score(y, y_oof))
    acc_std = float(cv_acc_folds.std()) if cv_acc_folds is not None else 0.0
    f1_mean = float(cv_f1_folds.mean()) if cv_f1_folds is not None else float(f1_score(y, y_oof, average="macro", zero_division=0))
    f1_std = float(cv_f1_folds.std()) if cv_f1_folds is not None else 0.0
    oof_acc = float(accuracy_score(y, y_oof))
    oof_macro_f1 = float(f1_score(y, y_oof, average="macro", zero_division=0))

    header = (
        f"Experiment: {exp_name}\n"
        f"Features: {len(feature_cols)} | Unique GT segments: {len(y)}\n"
        f"5-Fold CV Accuracy: {acc_mean*100:.2f}% (+/- {acc_std*100:.2f}%)\n"
        f"5-Fold Macro F1   : {f1_mean*100:.2f}% (+/- {f1_std*100:.2f}%)\n"
        f"OOF Overall Acc   : {oof_acc*100:.2f}% | OOF Macro F1: {oof_macro_f1*100:.2f}%\n"
        f"Grouped 5-Class Diagnostic -> Acc: {g5_acc*100:.2f}% | Macro F1: {g5_f1*100:.2f}%\n"
    )
    full_txt = (
        f"{header}\n=== 8-Class OOF Report (Material Preserved) ===\n{rep_txt}\n"
        f"=== Secondary 5-Class Grouped Diagnostic (All Roofs Merged) ===\n{g5_rep}\n"
    )
    (out_dir / "report.txt").write_text(full_txt, encoding="utf-8")

    # Plot Confusion Matrix & Top-15 Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    cm = confusion_matrix(y, y_oof, labels=present_ids)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=present_names)
    disp.plot(ax=axes[0], cmap="Blues", xticks_rotation=35, colorbar=False)
    axes[0].set_title(f"{exp_name}\nConfusion Matrix (5-Fold OOF)", fontweight="bold")

    imp = pd.Series(importances, index=feature_cols).sort_values(ascending=True)
    imp.tail(15).plot(kind="barh", ax=axes[1], color="#1f77b4")
    axes[1].set_title("Top 15 Feature Importances", fontweight="bold")
    axes[1].set_xlabel("Importance")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    per_class_f1 = {name: round(float(rep_dict[name]["f1-score"]), 4) for name in present_names if name in rep_dict}
    summary = {
        "exp_name": exp_name,
        "n_features": int(len(feature_cols)),
        "n_unique_segments": int(len(y)),
        "cv_acc_mean": round(acc_mean, 4),
        "cv_acc_std": round(acc_std, 4),
        "cv_macro_f1_mean": round(f1_mean, 4),
        "cv_macro_f1_std": round(f1_std, 4),
        "oof_acc": round(oof_acc, 4),
        "oof_macro_f1": round(oof_macro_f1, 4),
        "grouped_5_acc": round(g5_acc, 4),
        "grouped_5_macro_f1": round(g5_f1, 4),
        "per_class_f1": per_class_f1,
        "seng_karat_f1": per_class_f1.get("Atap_Seng_Karat", 0.0),
        "air_f1": per_class_f1.get("Air", 0.0),
        "notes": notes,
    }
    if extra_meta:
        summary.update(extra_meta)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_rf_5fold(
    X: np.ndarray,
    y: np.ndarray,
    feature_cols: list[str],
    out_dir: Path,
    exp_name: str,
    notes: str = "",
    extra_meta: dict | None = None,
) -> tuple[RandomForestClassifier, np.ndarray, dict]:
    """Run standard 5-Fold Stratified OOF CV + fit final RF on full X, y."""
    clf = make_rf()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(clf, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_f1 = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    y_oof = cross_val_predict(clf, X, y, cv=cv, n_jobs=-1)

    clf.fit(X, y)
    summary = compute_oof_metrics_and_save(
        y=y,
        y_oof=y_oof,
        feature_cols=feature_cols,
        importances=clf.feature_importances_,
        cv_acc_folds=cv_acc,
        cv_f1_folds=cv_f1,
        out_dir=out_dir,
        exp_name=exp_name,
        notes=notes,
        extra_meta=extra_meta,
    )
    return clf, y_oof, summary


def render_material_map(
    rgb_smo: np.ndarray,
    roi_s: np.ndarray,
    segs: np.ndarray,
    seg_ids: np.ndarray,
    preds: np.ndarray,
    out_png: Path,
    title: str = "Klasifikasi OBIA + Random Forest",
) -> pd.DataFrame:
    """Render full-kelurahan RGB overlay map and return class area composition."""
    max_id = int(segs.max())
    lut_rgb = np.zeros((max_id + 1, 3), dtype=np.uint8)
    lut_cls = np.zeros(max_id + 1, dtype=np.int32)
    for sid, cid in zip(seg_ids, preds):
        lut_rgb[int(sid)] = CLASS_META[int(cid)][1]
        lut_cls[int(sid)] = int(cid)

    pred_rgb = lut_rgb[segs]
    pred_cls_map = lut_cls[segs]
    ov = rgb_smo.copy()
    ov[roi_s] = (0.45 * rgb_smo[roi_s] + 0.55 * pred_rgb[roi_s]).astype(np.uint8)
    ov[~roi_s] = (ov[~roi_s] * 0.25).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(ov)
    patches = [Patch(facecolor=np.array(rgb) / 255.0, label=nm) for _, (nm, rgb) in CLASS_META.items()]
    ax.legend(handles=patches, loc="lower left", fontsize=8, framealpha=0.92, ncol=2)
    ax.set_title(title, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    roi_tot = max(int(roi_s.sum()), 1)
    rows = []
    for cid, (nm, _) in CLASS_META.items():
        pct = float((pred_cls_map[roi_s] == cid).sum() / roi_tot * 100.0)
        rows.append({"class_id": cid, "class_name": nm, "area_pct": round(pct, 2)})
    return pd.DataFrame(rows)
