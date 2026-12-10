"""Interactive & Headless Ground Control Point (GCP) Picker for Stage 08 / Exp 3B+3C.

Lets the user pick >= 4 clear road intersections on the 0.5x working image
(`results/05_enhanced/{KEL_SLUG}_enhanced.jpg`) and paste WGS84 `"lat, lon"`
coordinates from Google Maps / Google Earth to build a homography matrix.

Controls (GUI mode):
  - Left Click           : Pick pixel (x_s, y_s) and input "lat, lon"
  - Right/Middle Drag    : Pan map
  - Mouse Wheel / +/-    : Zoom in / out
  - Z                    : Undo last GCP
  - S                    : Save GCP JSON
  - Q / Esc              : Save & Quit
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from common_obia import ENHANCED_DIR, EXP_OUT_DIR, ROI_DIR, SCALE, find_roi_and_mask


def compute_gcp_homography(gcps: list[dict]) -> tuple[np.ndarray | None, float | None, list[float]]:
    """Compute homography (lon, lat) -> (x_s, y_s) and reprojection RMSE in pixels."""
    if len(gcps) < 4:
        return None, None, []

    src_ll = np.array([[float(g["lon"]), float(g["lat"])] for g in gcps], dtype=np.float64)
    dst_xy = np.array([[float(g["x_s"]), float(g["y_s"])] for g in gcps], dtype=np.float64)
    method = 0 if len(gcps) == 4 else cv2.RANSAC
    H_mat, _ = cv2.findHomography(src_ll, dst_xy, method=method, ransacReprojThreshold=5.0)
    if H_mat is None:
        return None, None, []

    proj_xy = cv2.perspectiveTransform(src_ll.reshape(-1, 1, 2), H_mat).reshape(-1, 2)
    errs = np.linalg.norm(proj_xy - dst_xy, axis=1)
    rmse_px = float(np.sqrt(np.mean(errs ** 2)))
    return H_mat, rmse_px, [round(float(e), 3) for e in errs]


def parse_lat_lon(raw_str: str) -> tuple[float, float]:
    """Parse 'lat, lon' string (e.g. from Google Maps right-click copy)."""
    cleaned = raw_str.strip().strip("()")
    parts = [p for p in re.split(r"[\s,;]+", cleaned) if p]
    if len(parts) != 2:
        raise ValueError("Format harus dua angka 'lat, lon', misal: -6.151234, 106.801234")
    lat = float(parts[0])
    lon = float(parts[1])
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"Koordinat di luar rentang WGS84 valid: lat={lat}, lon={lon}")
    return lat, lon


def validate_gcp_file(gcp_json: Path) -> dict:
    """Validate an existing GCP JSON file headlessly and print homography diagnostics."""
    if not gcp_json.exists():
        raise FileNotFoundError(f"File GCP tidak ditemukan: {gcp_json}")

    data = json.loads(gcp_json.read_text(encoding="utf-8"))
    gcps = data.get("gcps", data) if isinstance(data, dict) else data
    if not isinstance(gcps, list):
        raise ValueError("Struktur JSON GCP tidak valid (harus berisi list 'gcps').")

    for idx, g in enumerate(gcps, start=1):
        for k in ("x_s", "y_s", "lat", "lon"):
            if k not in g:
                raise ValueError(f"GCP #{idx} kekurangan field '{k}'")
        lat, lon = float(g["lat"]), float(g["lon"])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError(f"GCP #{idx} koordinat tidak valid: lat={lat}, lon={lon}")

    H_mat, rmse_px, errs = compute_gcp_homography(gcps)
    if H_mat is None:
        raise RuntimeError(f"Gagal membentuk homography dari {len(gcps)} GCP (minimal 4 titik non-kolinear).")

    kel = data.get("kelurahan", "Unknown") if isinstance(data, dict) else "Unknown"
    print(f"[GCP Validate] File       : {gcp_json}")
    print(f"[GCP Validate] Kelurahan  : {kel}")
    print(f"[GCP Validate] Jumlah GCP : {len(gcps)}")
    print(f"[GCP Validate] RMSE (px)  : {rmse_px:.3f} px (skala 0.5x)")
    print(f"[GCP Validate] Error/titik: {errs}")
    return {
        "kelurahan": kel,
        "n_gcps": len(gcps),
        "rmse_px": round(rmse_px, 4),
        "per_point_err_px": errs,
        "H_mat": H_mat,
    }


def save_gcp_json(out_path: Path, kelurahan: str, shape_05x: tuple[int, int], gcps: list[dict]) -> float | None:
    """Save GCP JSON with computed RMSE metadata."""
    _, rmse_px, _ = compute_gcp_homography(gcps)
    payload = {
        "kelurahan": kelurahan,
        "image_shape_05x": [int(shape_05x[0]), int(shape_05x[1])],
        "rmse_px": round(rmse_px, 4) if rmse_px is not None else None,
        "gcps": gcps,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return rmse_px


class GcpPickerApp:
    """Tkinter + Pillow GUI for selecting GCPs on 0.5x enhanced kelurahan imagery."""

    def __init__(self, root, kelurahan: str, out_path: Path):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.root = root
        self.kelurahan = kelurahan
        self.kel_slug = kelurahan.replace(" ", "-")
        self.out_path = out_path

        img_path = ENHANCED_DIR / f"{self.kel_slug}_enhanced.jpg"
        _, mask_path = find_roi_and_mask(kelurahan)
        if not img_path.exists():
            raise FileNotFoundError(f"Citra Stage 05 tidak ditemukan: {img_path}")

        bgr_full = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        H, W = bgr_full.shape[:2]
        self.Hs, self.Ws = int(H * SCALE), int(W * SCALE)
        bgr_s = cv2.resize(bgr_full, (self.Ws, self.Hs), interpolation=cv2.INTER_AREA)
        self.rgb_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2RGB)
        if mask_path and mask_path.exists():
            m_full = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            self.roi_s = cv2.resize((m_full > 0).astype(np.uint8), (self.Ws, self.Hs), interpolation=cv2.INTER_NEAREST) > 0
        else:
            self.roi_s = np.ones((self.Hs, self.Ws), dtype=bool)

        self.pil_img = Image.fromarray(self.rgb_s)
        self.gcps: list[dict] = []
        if out_path.exists():
            raw = json.loads(out_path.read_text(encoding="utf-8"))
            self.gcps = raw.get("gcps", []) if isinstance(raw, dict) else raw

        self.zoom = 0.45
        self.cx = self.Ws / 2.0
        self.cy = self.Hs / 2.0
        self.pan_start = None
        self.photo = None

        self.root.title(f"GCP Picker - {self.kelurahan} (Skala 0.5x)")
        self.root.geometry("1280x820")
        self._build_ui()
        self.root.after(80, self.redraw)
        self.root.protocol("WM_DELETE_WINDOW", self.save_and_quit)

    def _build_ui(self):
        tk = self.tk
        ctrl = tk.Frame(self.root, bg="#1e1e1e", padx=8, pady=6)
        ctrl.pack(side=tk.TOP, fill=tk.X)
        self.status_lbl = tk.Label(ctrl, text="", bg="#1e1e1e", fg="#f1f5f9", font=("Segoe UI", 10, "bold"))
        self.status_lbl.pack(side=tk.LEFT, padx=6)

        tk.Button(ctrl, text="Simpan & Keluar (Q)", bg="#0e639c", fg="white", padx=8, command=self.save_and_quit).pack(side=tk.RIGHT, padx=3)
        tk.Button(ctrl, text="Simpan (S)", bg="#2e7d32", fg="white", padx=8, command=self.save_now).pack(side=tk.RIGHT, padx=3)
        tk.Button(ctrl, text="Undo (Z)", bg="#8c4a00", fg="white", padx=8, command=self.undo_last).pack(side=tk.RIGHT, padx=3)
        tk.Button(ctrl, text="Zoom -", bg="#3c3c3c", fg="white", padx=6, command=lambda: self.adjust_zoom(0.8)).pack(side=tk.RIGHT, padx=2)
        tk.Button(ctrl, text="Zoom +", bg="#3c3c3c", fg="white", padx=6, command=lambda: self.adjust_zoom(1.25)).pack(side=tk.RIGHT, padx=2)

        self.canvas = tk.Canvas(self.root, bg="black", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.on_left_click)
        self.canvas.bind("<Button-3>", self.on_pan_start)
        self.canvas.bind("<B3-Motion>", self.on_pan_move)
        self.canvas.bind("<Button-2>", self.on_pan_start)
        self.canvas.bind("<B2-Motion>", self.on_pan_move)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.root.bind("<Key>", self.on_key)
        self._update_status()

    def _update_status(self, extra: str = ""):
        _, rmse_px, _ = compute_gcp_homography(self.gcps)
        rmse_txt = f"{rmse_px:.2f} px" if rmse_px is not None else "butuh >= 4 titik"
        base = f"[{self.kelurahan}] GCP: {len(self.gcps)} | RMSE: {rmse_txt} | Zoom: {self.zoom:.2f}x | Klik Kiri: Tambah GCP"
        self.status_lbl.config(text=f"{base} | {extra}" if extra else base)

    def screen_to_img(self, sx: float, sy: float) -> tuple[int, int]:
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        x0 = self.cx - (cw / 2.0) / self.zoom
        y0 = self.cy - (ch / 2.0) / self.zoom
        return int(round(x0 + sx / self.zoom)), int(round(y0 + sy / self.zoom))

    def on_left_click(self, event):
        from tkinter import messagebox, simpledialog

        ix, iy = self.screen_to_img(event.x, event.y)
        if not (0 <= ix < self.Ws and 0 <= iy < self.Hs):
            return

        val = simpledialog.askstring(
            "Input Koordinat Google Maps / Earth",
            f"Piksel (x_s={ix}, y_s={iy})\nMasukkan 'lat, lon' (contoh: -6.151234, 106.801234):",
            parent=self.root,
        )
        if not val:
            return
        try:
            lat, lon = parse_lat_lon(val)
        except ValueError as exc:
            messagebox.showerror("Input Tidak Valid", str(exc), parent=self.root)
            return

        if 100.0 <= lat <= 115.0 and -10.0 <= lon <= 0.0:
            if messagebox.askyesno(
                "Koordinat Terbalik?",
                f"Anda memasukkan lat={lat}, lon={lon}. Untuk Jakarta, biasanya lat ~ -6.15 dan lon ~ 106.80.\nTukar menjadi lat={lon}, lon={lat}?",
                parent=self.root,
            ):
                lat, lon = lon, lat

        next_id = len(self.gcps) + 1
        self.gcps.append({"id": next_id, "x_s": ix, "y_s": iy, "lat": lat, "lon": lon})
        self._update_status()
        self.redraw()

    def on_pan_start(self, event):
        self.pan_start = (event.x, event.y)

    def on_pan_move(self, event):
        if self.pan_start is None:
            return
        dx = (event.x - self.pan_start[0]) / self.zoom
        dy = (event.y - self.pan_start[1]) / self.zoom
        self.cx = float(np.clip(self.cx - dx, 0, self.Ws))
        self.cy = float(np.clip(self.cy - dy, 0, self.Hs))
        self.pan_start = (event.x, event.y)
        self.redraw()

    def adjust_zoom(self, factor: float):
        self.zoom = float(np.clip(self.zoom * factor, 0.2, 8.0))
        self._update_status()
        self.redraw()

    def on_wheel(self, event):
        self.adjust_zoom(1.25 if event.delta > 0 else 0.8)

    def undo_last(self):
        if self.gcps:
            self.gcps.pop()
            self._update_status("Undo 1 GCP")
            self.redraw()

    def save_now(self):
        rmse = save_gcp_json(self.out_path, self.kelurahan, (self.Ws, self.Hs), self.gcps)
        rmse_msg = f" (RMSE={rmse:.2f} px)" if rmse is not None else ""
        self._update_status(f"Tersimpan {len(self.gcps)} GCP ke {self.out_path.name}{rmse_msg}")

    def save_and_quit(self):
        if self.gcps:
            save_gcp_json(self.out_path, self.kelurahan, (self.Ws, self.Hs), self.gcps)
            print(f"[GCP Picker] {len(self.gcps)} GCP disimpan ke {self.out_path}")
        self.root.destroy()

    def on_key(self, event):
        ch = event.char
        if ch in ("z", "Z"):
            self.undo_last()
        elif ch in ("s", "S"):
            self.save_now()
        elif ch in ("q", "Q") or event.keysym == "Escape":
            self.save_and_quit()
        elif ch in ("+", "="):
            self.adjust_zoom(1.25)
        elif ch in ("-", "_"):
            self.adjust_zoom(0.8)

    def redraw(self):
        cw = max(10, self.canvas.winfo_width())
        ch = max(10, self.canvas.winfo_height())
        zw = cw / self.zoom
        zh = ch / self.zoom
        x0 = self.cx - zw / 2.0
        y0 = self.cy - zh / 2.0

        ix1 = max(0, int(np.floor(x0)))
        iy1 = max(0, int(np.floor(y0)))
        ix2 = min(self.Ws, int(np.ceil(x0 + zw)))
        iy2 = min(self.Hs, int(np.ceil(y0 + zh)))

        self.canvas.delete("all")
        if ix2 > ix1 and iy2 > iy1:
            crop = self.pil_img.crop((ix1, iy1, ix2, iy2))
            dw = max(1, int(round((ix2 - ix1) * self.zoom)))
            dh = max(1, int(round((iy2 - iy1) * self.zoom)))
            resized = crop.resize((dw, dh), self.Image.Resampling.BILINEAR)
            self.photo = self.ImageTk.PhotoImage(resized)
            ox = int(round((ix1 - x0) * self.zoom))
            oy = int(round((iy1 - y0) * self.zoom))
            self.canvas.create_image(ox, oy, anchor=self.tk.NW, image=self.photo)

        r = max(5, int(round(5.0 * self.zoom)))
        for g in self.gcps:
            sx = (float(g["x_s"]) - x0) * self.zoom
            sy = (float(g["y_s"]) - y0) * self.zoom
            if 0 <= sx <= cw and 0 <= sy <= ch:
                self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r, fill="#facc15", outline="#991b1b", width=2)
                self.canvas.create_text(sx + r + 4, sy - r, text=f"#{g['id']}", fill="#fef08a", anchor=self.tk.W, font=("Segoe UI", 10, "bold"))


def main():
    parser = argparse.ArgumentParser(description="Interactive GCP Picker for Tambora imagery")
    parser.add_argument("--kelurahan", type=str, default="Duri Selatan", help="Nama kelurahan")
    parser.add_argument("--gcp-json", type=Path, default=None, help="Path output/input GCP JSON")
    parser.add_argument("--validate-only", action="store_true", help="Validasi JSON GCP secara headless")
    args = parser.parse_args()

    slug = args.kelurahan.replace(" ", "-")
    gcp_path = args.gcp_json or (EXP_OUT_DIR / "gcp" / f"{slug}_gcp.json")

    if args.validate_only:
        validate_gcp_file(gcp_path)
        return

    import tkinter as tk
    root = tk.Tk()
    GcpPickerApp(root, args.kelurahan, gcp_path)
    root.mainloop()


if __name__ == "__main__":
    main()
