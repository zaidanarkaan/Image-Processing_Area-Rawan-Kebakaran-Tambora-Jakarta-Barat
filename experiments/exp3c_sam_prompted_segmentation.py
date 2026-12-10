"""Experiment 3C (Saran 3C): SAM/FastSAM Prompted vs Edge-Aware MBI Segmentation.

Detects whether `ultralytics` (SAM/FastSAM) or `segment_anything` + `torch` are
available to generate prompted object masks from MBI peaks and GT points.
When deep-learning packages are not installed, prints installation instructions
and runs `--backend classical-mbi` (MBI-guided Felzenszwalb edge-aware
segmentation) so edge-aligned boundaries can be evaluated immediately against
regular SLIC superpixels using the exact same 47 features & 5-Fold CV.
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import peak_local_max
from skimage.segmentation import felzenszwalb, mark_boundaries

from common_obia import (
    EXP_OUT_DIR,
    GT_CSV,
    SCALE,
    build_labeled_dataset,
    evaluate_rf_5fold,
    load_calibration,
    load_kelurahan_rasters,
    render_material_map,
)
from exp2_mbi_glcm_features import compute_mbi_msi, extract_47_features


def check_dl_backends() -> dict[str, bool]:
    """Check availability of torch, ultralytics, and segment_anything."""
    return {
        "torch": importlib.util.find_spec("torch") is not None,
        "ultralytics": importlib.util.find_spec("ultralytics") is not None,
        "segment_anything": importlib.util.find_spec("segment_anything") is not None,
    }


def generate_mbi_prompt_points(
    mbi_map: np.ndarray,
    roi_s: np.ndarray,
    df_gt_kel: pd.DataFrame,
    gsd_s: float,
    max_mbi_peaks: int = 800,
) -> np.ndarray:
    """Generate (x, y) prompt points from MBI local maxima + GT click locations."""
    min_dist = max(4, int(round(3.0 / gsd_s)))
    coords_yx = peak_local_max(
        mbi_map,
        min_distance=min_dist,
        threshold_abs=float(np.percentile(mbi_map[roi_s], 75)),
        labels=roi_s.astype(np.uint8),
        num_peaks=max_mbi_peaks,
    )
    pts_mbi = coords_yx[:, ::-1]  # -> (x, y)
    if len(df_gt_kel) > 0:
        pts_gt = df_gt_kel[["x_s", "y_s"]].values.astype(np.int32)
        return np.vstack([pts_mbi, pts_gt])
    return pts_mbi


def run_sam_prompted_segmentation(
    rgb_smo: np.ndarray,
    roi_s: np.ndarray,
    mbi_map: np.ndarray,
    df_gt_kel: pd.DataFrame,
    gsd_s: float,
    weights_path: Path | None = None,
) -> np.ndarray:
    """Run SAM / FastSAM prompted segmentation on tiles with MBI + GT point prompts."""
    import torch  # noqa: F401
    prompt_pts = generate_mbi_prompt_points(mbi_map, roi_s, df_gt_kel, gsd_s)
    Hs, Ws = roi_s.shape
    segs = np.zeros((Hs, Ws), dtype=np.int32)
    next_id = 1

    if importlib.util.find_spec("ultralytics") is not None:
        from ultralytics import FastSAM, SAM
        model_file = str(weights_path) if weights_path else "FastSAM-s.pt"
        model = SAM(model_file) if "sam" in model_file.lower() and "fast" not in model_file.lower() else FastSAM(model_file)
        tile_sz = 1024
        for y0 in range(0, Hs, tile_sz):
            for x0 in range(0, Ws, tile_sz):
                y1, x1 = min(Hs, y0 + tile_sz), min(Ws, x0 + tile_sz)
                if not roi_s[y0:y1, x0:x1].any():
                    continue
                in_tile = (
                    (prompt_pts[:, 0] >= x0) & (prompt_pts[:, 0] < x1) &
                    (prompt_pts[:, 1] >= y0) & (prompt_pts[:, 1] < y1)
                )
                pts_local = prompt_pts[in_tile] - np.array([x0, y0])
                if len(pts_local) == 0:
                    continue
                res = model.predict(
                    rgb_smo[y0:y1, x0:x1],
                    points=pts_local[:64].tolist(),
                    labels=[1] * min(len(pts_local), 64),
                    verbose=False,
                )
                if res and res[0].masks is not None:
                    for m in res[0].masks.data.cpu().numpy():
                        mb = (m > 0.5) & roi_s[y0:y1, x0:x1]
                        if mb.sum() >= 16:
                            segs[y0:y1, x0:x1][mb] = next_id
                            next_id += 1
        return segs

    if importlib.util.find_spec("segment_anything") is not None:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        ckpt = str(weights_path) if weights_path else "sam_vit_b_01ec64.pth"
        sam = sam_model_registry["vit_b"](checkpoint=ckpt)
        mask_gen = SamAutomaticMaskGenerator(sam, points_per_side=32, min_mask_region_area=25)
        masks = mask_gen.generate(rgb_smo)
        for m in sorted(masks, key=lambda d: -d["area"]):
            mb = m["segmentation"] & roi_s
            if mb.any():
                segs[mb] = next_id
                next_id += 1
        return segs

    raise RuntimeError("No SAM backend installed.")


def run_classical_mbi_felzenszwalb(
    rgb_smo: np.ndarray,
    roi_s: np.ndarray,
    mbi_map: np.ndarray,
    gsd_s: float,
) -> np.ndarray:
    """Edge-aware MBI-guided Felzenszwalb segmentation (classical fallback for SAM)."""
    mbi_scale = float(np.percentile(mbi_map[roi_s], 98)) + 1e-5
    mbi_norm = np.clip(mbi_map / mbi_scale, 0.0, 1.0).astype(np.float32)

    # 4-channel edge-aware image: normalized RGB + weighted MBI structural contrast
    rgb_norm = rgb_smo.astype(np.float32) / 255.0
    guided = np.dstack([rgb_norm, (0.45 * mbi_norm)[..., None]])

    min_size_px = int(np.clip(round(6.0 / (gsd_s ** 2)), 35, 80))
    segs = felzenszwalb(
        guided,
        scale=45.0,
        sigma=0.8,
        min_size=min_size_px,
        channel_axis=-1,
    )
    segs = segs.astype(np.int32) + 1
    segs[~roi_s] = 0
    return segs


def save_boundary_comparison(
    rgb_smo: np.ndarray,
    segs: np.ndarray,
    roi_s: np.ndarray,
    out_png: Path,
    title: str,
) -> None:
    """Save zoomed ROI crop showing object boundaries overlaid on smoothed RGB."""
    ys, xs = np.where(roi_s)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    half = 450
    y1, y2 = max(0, cy - half), min(rgb_smo.shape[0], cy + half)
    x1, x2 = max(0, cx - half), min(rgb_smo.shape[1], cx + half)

    crop_img = rgb_smo[y1:y2, x1:x2]
    crop_seg = segs[y1:y2, x1:x2]
    vis = mark_boundaries(crop_img, crop_seg, color=(1, 1, 0), mode="inner")

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(vis)
    ax.set_title(title, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Exp 3C: SAM/FastSAM vs Edge-Aware MBI Segmentation")
    parser.add_argument(
        "--backend",
        choices=["auto", "sam", "classical-mbi"],
        default="auto",
        help="Segmentation backend (auto uses SAM if installed, otherwise classical-mbi)",
    )
    parser.add_argument("--weights", type=Path, default=None, help="Optional SAM/FastSAM checkpoint path")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = EXP_OUT_DIR / "exp3c_sam_segmentation"
    out_dir.mkdir(parents=True, exist_ok=True)

    dl_avail = check_dl_backends()
    has_sam = dl_avail["torch"] and (dl_avail["ultralytics"] or dl_avail["segment_anything"])

    if args.backend == "sam" and not has_sam:
        raise RuntimeError(
            "Backend --backend sam diminta, tetapi torch + (ultralytics / segment_anything) belum terpasang.\n"
            "Install terlebih dahulu dengan:\n"
            "  pip install torch torchvision ultralytics segment-anything"
        )

    use_sam = (args.backend == "sam") or (args.backend == "auto" and has_sam)
    if not use_sam and args.backend == "auto":
        print(
            "[Exp 3C] Info: Paket deep learning (torch / ultralytics / segment_anything) tidak terpasang.\n"
            "         Untuk mencoba SAM/FastSAM asli, install: pip install torch torchvision ultralytics segment-anything\n"
            "         Menjalankan fallback otomatis: --backend classical-mbi (MBI-guided Felzenszwalb)."
        )

    df_calib = load_calibration()
    df_gt = pd.read_csv(GT_CSV)
    kel_name = "Duri Selatan"
    gsd_m = float(df_calib.loc[df_calib["kelurahan"] == kel_name, "gsd_meter_per_pixel"].iloc[0])

    rasters = load_kelurahan_rasters(kel_name, gsd_m, SCALE)
    mbi_map, _ = compute_mbi_msi(rasters["rgb_smo"], rasters["gsd_s"])

    if use_sam:
        backend_name = "sam_prompted"
        print(f"[Exp 3C] Running SAM/FastSAM prompted segmentation for {kel_name}...")
        segs = run_sam_prompted_segmentation(
            rasters["rgb_smo"],
            rasters["roi_s"],
            mbi_map,
            df_gt[df_gt["kelurahan"] == kel_name],
            rasters["gsd_s"],
            weights_path=args.weights,
        )
    else:
        backend_name = "classical_mbi_felzenszwalb"
        print(f"[Exp 3C] Running MBI-guided Felzenszwalb edge-aware segmentation for {kel_name}...")
        segs = run_classical_mbi_felzenszwalb(
            rasters["rgb_smo"],
            rasters["roi_s"],
            mbi_map,
            rasters["gsd_s"],
        )

    n_objects = int(len(np.unique(segs)) - (1 if 0 in segs else 0))
    print(f"[Exp 3C] Total segmented objects inside ROI ({backend_name}): {n_objects}")

    df_feat = extract_47_features(rasters, segs)
    assert not df_feat.isna().any().any(), "NaN found in Exp 3C features!"

    df_train, gt_meta = build_labeled_dataset(df_gt, {kel_name: segs}, {kel_name: df_feat})
    min_cls_cnt = min(gt_meta["class_counts"].values()) if gt_meta["class_counts"] else 0
    if min_cls_cnt < 5:
        raise RuntimeError(
            f"Kelas GT terkecil hanya punya {min_cls_cnt} segmen unik (<5 untuk 5-Fold CV): {gt_meta['class_counts']}"
        )

    feature_cols = [c for c in df_train.columns if c not in ("kelurahan", "seg_id", "class_id", "class_name")]
    X = df_train[feature_cols].values
    y = df_train["class_id"].values

    clf, _, summary = evaluate_rf_5fold(
        X=X,
        y=y,
        feature_cols=feature_cols,
        out_dir=out_dir,
        exp_name=f"Exp 3C: Edge-Aware Segmentation ({backend_name}, 47 Features)",
        notes=f"Segmentasi berbasis batas objek ({backend_name}, {n_objects} objek) menggantikan grid SLIC reguler, dievaluasi dengan 47 fitur.",
        extra_meta={
            "gt_meta": gt_meta,
            "backend": backend_name,
            "dl_packages_available": dl_avail,
            "n_segmented_objects": n_objects,
        },
    )

    summary["runtime_sec"] = round(time.time() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_boundary_comparison(
        rasters["rgb_smo"],
        segs,
        rasters["roi_s"],
        out_dir / "Duri-Selatan_boundaries.png",
        title=f"Exp 3C Boundaries ({backend_name}, {n_objects} objek)",
    )

    preds_all = clf.predict(df_feat[feature_cols].values)
    df_comp = render_material_map(
        rasters["rgb_smo"],
        rasters["roi_s"],
        segs,
        df_feat["seg_id"].values,
        preds_all,
        out_dir / "Duri-Selatan_map.png",
        title=f"Exp 3C ({backend_name}): Peta Material Duri Selatan",
    )
    df_comp.to_csv(out_dir / "Duri-Selatan_composition.csv", index=False)

    print(f"[Exp 3C] 8-Class CV Acc: {summary['cv_acc_mean']*100:.2f}% | Macro F1: {summary['cv_macro_f1_mean']*100:.2f}%")
    print(f"[Exp 3C] Grouped 5-Class Acc: {summary['grouped_5_acc']*100:.2f}% | Macro F1: {summary['grouped_5_macro_f1']*100:.2f}%")
    print(f"[Exp 3C] Seng Karat F1: {summary['seng_karat_f1']:.4f} | Air F1: {summary['air_f1']:.4f}")
    print(f"[Exp 3C] Done in {summary['runtime_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
