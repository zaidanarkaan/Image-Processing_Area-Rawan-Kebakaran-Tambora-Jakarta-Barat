"""
Alat Bantu Interaktif Pengambilan Sampel Ground Truth (Tahap 08 - OBIA + Machine Learning)
Menggunakan Tkinter + Pillow (mendukung seluruh 11 kelurahan, macOS trackpad/keyboard, dan panduan active sampling).

Kontrol:
  - Dropdown Kelurahan               : Ganti kelurahan (otomatis simpan sementara di memori)
  - Klik tombol / tombol angka 1..8  : Pilih kelas objek
  - Klik Kiri pada citra (dalam ROI) : Tambah titik sampel (cegah duplikat <= 2 px)
  - Option/Alt + Klik Kiri atau X    : Hapus titik terdekat dari kursor
  - Drag Kanan / Tengah / Shift+Kiri : Geser peta (Pan)
  - Panah / W A S D                  : Geser peta halus dengan keyboard
  - Scroll Mouse / tombol +/-        : Zoom in / Zoom out di sekitar kursor
  - Tombol R                         : Reset tampilan pas area ROI
  - Tombol H                         : Tampilkan / sembunyikan titik sampel
  - Tombol N                         : Lompat ke kandidat active sampling berikutnya (jika ada)
  - Tombol Z                         : Undo titik terakhir di kelurahan aktif
  - Tombol S                         : Simpan ke CSV
  - Tombol Q / Esc                   : Simpan & keluar
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SPATIAL_CSV = BASE_DIR / "results" / "03_spatial_preparation" / "spatial_calibration.csv"
ENHANCED_DIR = BASE_DIR / "results" / "05_enhanced"
ROI_DIR = BASE_DIR / "results" / "02_ROI"
OUT_DIR = BASE_DIR / "results" / "08_ml_object_detection"
EXP_ACTIVE_DIR = BASE_DIR / "results" / "experiments" / "exp3a_self_training"
SAMPLE_CSV = OUT_DIR / "ground_truth_samples.csv"
SCALE = 0.5

CLASSES = {
    1: ("Atap_Genteng",     "#e66e28"),
    2: ("Atap_Seng_Cerah",  "#f5f5f5"),
    3: ("Atap_Seng_Karat",  "#96501e"),
    4: ("Atap_Asbes_Beton", "#a5a5a5"),
    5: ("Jalan",            "#0082ff"),
    6: ("Pohon_Vegetasi",   "#28be28"),
    7: ("Air",              "#00d2dc"),
    8: ("Bayangan_Gang",    "#50283c"),
}


def load_kelurahan_list() -> list[str]:
    """Load official list of 11 kelurahan from spatial_calibration.csv."""
    if SPATIAL_CSV.exists():
        df_c = pd.read_csv(SPATIAL_CSV)
        return df_c["kelurahan"].tolist()
    return ["Duri Selatan"]


def find_kelurahan_assets(kel_name: str) -> tuple[Path, Path]:
    """Resolve Stage 05 enhanced image and Stage 02 ROI mask (supports space/hyphen names)."""
    patterns = (kel_name.replace(" ", "-"), kel_name, kel_name.replace("-", " "))
    img_path = next((ENHANCED_DIR / f"{p}_enhanced.jpg" for p in patterns if (ENHANCED_DIR / f"{p}_enhanced.jpg").exists()), None)
    mask_path = next((ROI_DIR / f"{p}_mask.png" for p in patterns if (ROI_DIR / f"{p}_mask.png").exists()), None)
    if img_path is None or mask_path is None:
        raise FileNotFoundError(
            f"Aset citra/mask untuk '{kel_name}' tidak ditemukan di {ENHANCED_DIR} / {ROI_DIR}"
        )
    return img_path, mask_path


def load_samples_csv(csv_path: Path) -> list[dict]:
    """Load existing ground truth samples safely preserving required 5-column schema."""
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    req = ["kelurahan", "x_s", "y_s", "class_id", "class_name"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan di {csv_path}: {missing}")
    return df[req].to_dict("records")


def save_samples_csv(samples: list[dict], csv_path: Path) -> None:
    """Save samples cleanly using standard 5-column schema."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["kelurahan", "x_s", "y_s", "class_id", "class_name"]
    df = pd.DataFrame(samples, columns=cols) if samples else pd.DataFrame(columns=cols)
    df.to_csv(csv_path, index=False)


def run_headless_check(csv_path: Path) -> None:
    """Verify all 11 kelurahan assets and existing ground truth CSV headlessly."""
    kels = load_kelurahan_list()
    print(f"[Check] Memeriksa aset {len(kels)} kelurahan...")
    for idx, k in enumerate(kels, start=1):
        img_p, msk_p = find_kelurahan_assets(k)
        print(f"  [{idx:2d}/{len(kels)}] {k:<15} -> OK ({img_p.name}, {msk_p.name})")

    samples = load_samples_csv(csv_path)
    df = pd.DataFrame(samples)
    has_nan = bool(df.isna().any().any()) if not df.empty else False
    print(f"[Check] Ground truth CSV ({csv_path}): {len(df)} baris | NaN={has_nan}")
    if not df.empty:
        print(df.groupby(["kelurahan", "class_name"]).size().unstack(fill_value=0))
    if has_nan:
        raise ValueError("Ditemukan NaN pada ground_truth_samples.csv!")
    print("[Check] Semua aset dan schema ground truth valid.")


class GroundTruthSamplerApp:
    """Interactive Tkinter + Pillow ground-truth annotation app."""

    def __init__(self, root, initial_kel: str, guide_csv: Path | None = None):
        import tkinter as tk
        from tkinter import messagebox, ttk
        from PIL import Image, ImageTk

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.Image = Image
        self.ImageTk = ImageTk
        self.root = root
        self.root.geometry("1360x860")

        self.kel_list = load_kelurahan_list()
        if initial_kel not in self.kel_list:
            initial_kel = self.kel_list[0]

        self.samples = load_samples_csv(SAMPLE_CSV)
        self.dirty = False
        self.active_cls = 1
        self.show_dots = tk.BooleanVar(value=True)
        self.show_guide = tk.BooleanVar(value=True)
        self.kel_var = tk.StringVar(value=initial_kel)
        self.custom_guide_csv = guide_csv
        self.guide_points: list[dict] = []
        self.guide_idx = 0

        self.zoom = 0.45
        self.cx = 0.0
        self.cy = 0.0
        self.pan_start = None
        self.photo = None
        self.last_cursor_img = None

        self._build_ui()
        self.load_kelurahan(initial_kel)
        self.root.protocol("WM_DELETE_WINDOW", self.save_and_quit)

    def _build_ui(self):
        tk = self.tk
        ttk = self.ttk

        # Baris 1: Pemilih Kelurahan + Tombol 8 Kelas + Badge Warna Aktif
        top = tk.Frame(self.root, bg="#1e1e1e", padx=6, pady=5)
        top.pack(side=tk.TOP, fill=tk.X)

        tk.Label(top, text="Kelurahan:", bg="#1e1e1e", fg="#e2e8f0", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=(2, 4))
        self.kel_combo = ttk.Combobox(top, textvariable=self.kel_var, values=self.kel_list, state="readonly", width=15)
        self.kel_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.kel_combo.bind("<<ComboboxSelected>>", lambda e: self.load_kelurahan(self.kel_var.get()))

        # Badge warna aktif (penting di macOS karena tombol native mengabaikan bg)
        self.active_badge = tk.Label(top, text="  AKTIF  ", bg=CLASSES[1][1], fg="black", font=("Arial", 9, "bold"), relief=tk.SOLID, bd=1, padx=6, pady=2)
        self.active_badge.pack(side=tk.LEFT, padx=(0, 6))

        self.cls_buttons = {}
        for cid, (cname, hexcol) in CLASSES.items():
            f_cls = tk.Frame(top, bg=hexcol, padx=2, pady=2)
            f_cls.pack(side=tk.LEFT, padx=2)
            btn = tk.Button(
                f_cls,
                text=f"[{cid}] {cname} (0)",
                relief=tk.RAISED,
                bd=1,
                padx=4,
                pady=2,
                font=("Arial", 9),
                command=lambda c=cid: self.set_class(c),
            )
            btn.pack()
            self.cls_buttons[cid] = (btn, f_cls)

        # Baris 2: Kontrol navigasi, penyimpanan & opsi
        ctrl = tk.Frame(self.root, bg="#252526", padx=6, pady=4)
        ctrl.pack(side=tk.TOP, fill=tk.X)

        self.status_lbl = tk.Label(ctrl, text="", bg="#252526", fg="#f1f5f9", font=("Arial", 10, "bold"))
        self.status_lbl.pack(side=tk.LEFT, padx=4)

        tk.Button(ctrl, text="Simpan & Keluar (Q)", padx=8, command=self.save_and_quit).pack(side=tk.RIGHT, padx=2)
        tk.Button(ctrl, text="Simpan (S)", padx=8, command=self.save_samples).pack(side=tk.RIGHT, padx=2)
        tk.Button(ctrl, text="Hapus Terdekat (X)", padx=6, command=self.delete_nearest_at_cursor).pack(side=tk.RIGHT, padx=2)
        tk.Button(ctrl, text="Undo (Z)", padx=6, command=self.undo_sample).pack(side=tk.RIGHT, padx=2)
        tk.Button(ctrl, text="Next Kandidat (N)", padx=6, command=self.jump_next_guide).pack(side=tk.RIGHT, padx=2)
        tk.Button(ctrl, text="Reset View (R)", padx=6, command=self.reset_view).pack(side=tk.RIGHT, padx=2)
        tk.Button(ctrl, text="Zoom -", padx=5, command=lambda: self.adjust_zoom(0.8)).pack(side=tk.RIGHT, padx=1)
        tk.Button(ctrl, text="Zoom +", padx=5, command=lambda: self.adjust_zoom(1.25)).pack(side=tk.RIGHT, padx=1)

        tk.Checkbutton(
            ctrl, text="Titik (H)", variable=self.show_dots, bg="#252526", fg="#f1f5f9",
            selectcolor="#1e1e1e", activebackground="#252526", command=self.redraw
        ).pack(side=tk.RIGHT, padx=4)
        tk.Checkbutton(
            ctrl, text="Target Cyan", variable=self.show_guide, bg="#252526", fg="#67e8f9",
            selectcolor="#1e1e1e", activebackground="#252526", command=self.redraw
        ).pack(side=tk.RIGHT, padx=4)

        self.canvas = tk.Canvas(self.root, bg="black", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Mouse bindings (mendukung Windows/Linux/macOS trackpad)
        self.canvas.bind("<Motion>", self.on_mouse_move)
        self.canvas.bind("<Button-1>", self.on_left_click)
        self.canvas.bind("<Shift-Button-1>", self.on_pan_start)
        self.canvas.bind("<Shift-B1-Motion>", self.on_pan_move)
        self.canvas.bind("<Shift-ButtonRelease-1>", self.on_pan_end)
        self.canvas.bind("<Button-2>", self.on_pan_start)
        self.canvas.bind("<B2-Motion>", self.on_pan_move)
        self.canvas.bind("<ButtonRelease-2>", self.on_pan_end)
        self.canvas.bind("<Button-3>", self.on_pan_start)
        self.canvas.bind("<B3-Motion>", self.on_pan_move)
        self.canvas.bind("<ButtonRelease-3>", self.on_pan_end)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self.zoom_at(1.2, e.x, e.y))
        self.canvas.bind("<Button-5>", lambda e: self.zoom_at(0.83, e.x, e.y))
        self.canvas.bind("<Configure>", lambda e: self.redraw())

        self.root.bind("<Key>", self.on_key)

    def load_kelurahan(self, kel_name: str):
        self.target_kel = kel_name
        self.kel_slug = kel_name.replace(" ", "-")
        img_path, mask_path = find_kelurahan_assets(kel_name)

        bgr_full = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask_full = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if bgr_full is None or mask_full is None:
            raise RuntimeError(f"Gagal membaca gambar/mask untuk {kel_name}")

        H, W = bgr_full.shape[:2]
        self.Hs, self.Ws = int(H * SCALE), int(W * SCALE)
        bgr_s = cv2.resize(bgr_full, (self.Ws, self.Hs), interpolation=cv2.INTER_AREA)
        self.rgb_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2RGB)
        self.roi_s = cv2.resize((mask_full > 0).astype(np.uint8), (self.Ws, self.Hs), interpolation=cv2.INTER_NEAREST) > 0
        self.pil_img = self.Image.fromarray(self.rgb_s)

        # Muat kandidat active sampling jika ada
        self.guide_points = []
        self.guide_idx = 0
        g_path = self.custom_guide_csv or (EXP_ACTIVE_DIR / f"active_sampling_candidates_{self.kel_slug}.csv")
        if g_path.exists():
            df_g = pd.read_csv(g_path)
            if "kelurahan" in df_g.columns:
                df_g = df_g[df_g["kelurahan"] == kel_name]
            self.guide_points = df_g.to_dict("records")

        self.root.title(f"Ground Truth Sampler - {self.target_kel} (Tahap 08 ML)")
        self.root.after(40, self.reset_view)

    def reset_view(self):
        ys, xs = np.where(self.roi_s)
        cw = max(200, self.canvas.winfo_width())
        ch = max(200, self.canvas.winfo_height())
        if len(xs) > 0:
            x1, x2 = float(xs.min()), float(xs.max())
            y1, y2 = float(ys.min()), float(ys.max())
            self.cx = (x1 + x2) / 2.0
            self.cy = (y1 + y2) / 2.0
            fit_z = min(cw / max(x2 - x1, 1.0), ch / max(y2 - y1, 1.0)) * 0.92
            self.zoom = float(np.clip(fit_z, 0.2, 8.0))
        else:
            self.cx, self.cy = self.Ws / 2.0, self.Hs / 2.0
            self.zoom = 0.45
        self._refresh_buttons()
        self.redraw()

    def set_class(self, cid: int):
        self.active_cls = cid
        self._refresh_buttons()

    def _refresh_buttons(self):
        kel_samples = [sp for sp in self.samples if sp["kelurahan"] == self.target_kel]
        counts = {k: 0 for k in CLASSES}
        for sp in kel_samples:
            cid = int(sp["class_id"])
            counts[cid] = counts.get(cid, 0) + 1

        for cid, (cname, hexcol) in CLASSES.items():
            btn, frame = self.cls_buttons[cid]
            is_act = (cid == self.active_cls)
            short_name = cname.replace("Atap_", "").replace("Pohon_", "")
            btn.config(
                text=f"[{cid}] {short_name} ({counts[cid]})",
                relief=self.tk.SUNKEN if is_act else self.tk.RAISED,
                font=("Arial", 9, "bold" if is_act else "normal"),
            )
            frame.config(bg="#facc15" if is_act else hexcol, padx=3 if is_act else 2, pady=3 if is_act else 2)

        cname, hexcol = CLASSES[self.active_cls]
        dark_fg = self.active_cls in (2, 4, 6, 7)
        self.active_badge.config(
            text=f" [{self.active_cls}] {cname} ",
            bg=hexcol,
            fg="black" if dark_fg else "white",
        )
        unsaved = " *" if self.dirty else ""
        guide_msg = f" | Target: {len(self.guide_points)}" if self.guide_points else ""
        self.status_lbl.config(
            text=f"{self.target_kel}: {len(kel_samples)} sampel (Total CSV: {len(self.samples)}{unsaved}){guide_msg} | Zoom: {self.zoom:.2f}x"
        )

    def screen_to_img(self, sx: float, sy: float) -> tuple[int, int]:
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        x0 = self.cx - (cw / 2.0) / self.zoom
        y0 = self.cy - (ch / 2.0) / self.zoom
        return int(round(x0 + sx / self.zoom)), int(round(y0 + sy / self.zoom))

    def on_mouse_move(self, event):
        self.last_cursor_img = self.screen_to_img(event.x, event.y)

    def on_left_click(self, event):
        # Alt / Option + Left Click -> hapus titik terdekat (berguna di laptop macOS)
        if event.state & 0x0008 or event.state & 0x0010:
            self.last_cursor_img = self.screen_to_img(event.x, event.y)
            self.delete_nearest_at_cursor()
            return

        ix, iy = self.screen_to_img(event.x, event.y)
        self.last_cursor_img = (ix, iy)
        if not (0 <= ix < self.Ws and 0 <= iy < self.Hs and self.roi_s[iy, ix]):
            return

        # Cegah duplikat klik dalam radius <= 2 px pada kelurahan yang sama
        for sp in reversed(self.samples):
            if sp["kelurahan"] == self.target_kel:
                if (int(sp["x_s"]) - ix) ** 2 + (int(sp["y_s"]) - iy) ** 2 <= 4:
                    self.status_lbl.config(text=f"Klik diabaikan (terlalu dekat titik yang sudah ada di {ix},{iy})")
                    return

        self.samples.append({
            "kelurahan": self.target_kel,
            "x_s": ix,
            "y_s": iy,
            "class_id": self.active_cls,
            "class_name": CLASSES[self.active_cls][0],
        })
        self.dirty = True
        self._refresh_buttons()
        self.redraw()

    def delete_nearest_at_cursor(self):
        if self.last_cursor_img is None:
            return
        ix, iy = self.last_cursor_img
        max_dist_px = max(12.0, 18.0 / self.zoom)
        best_idx = None
        best_d2 = max_dist_px ** 2
        for idx, sp in enumerate(self.samples):
            if sp["kelurahan"] != self.target_kel:
                continue
            d2 = (float(sp["x_s"]) - ix) ** 2 + (float(sp["y_s"]) - iy) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_idx = idx
        if best_idx is not None:
            removed = self.samples.pop(best_idx)
            self.dirty = True
            self._refresh_buttons()
            self.redraw()
            self.status_lbl.config(text=f"Dihapus titik {removed['class_name']} di ({removed['x_s']}, {removed['y_s']})")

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

    def on_pan_end(self, event):
        self.pan_start = None

    def zoom_at(self, factor: float, sx: float, sy: float):
        old_ix, old_iy = self.screen_to_img(sx, sy)
        new_zoom = float(np.clip(self.zoom * factor, 0.2, 8.0))
        if abs(new_zoom - self.zoom) < 1e-6:
            return
        self.zoom = new_zoom
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        self.cx = float(np.clip(old_ix - (sx - cw / 2.0) / self.zoom, 0, self.Ws))
        self.cy = float(np.clip(old_iy - (sy - ch / 2.0) / self.zoom, 0, self.Hs))
        self._refresh_buttons()
        self.redraw()

    def adjust_zoom(self, factor: float):
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        self.zoom_at(factor, cw / 2.0, ch / 2.0)

    def on_wheel(self, event):
        factor = 1.2 if event.delta > 0 else 0.83
        self.zoom_at(factor, event.x, event.y)

    def jump_next_guide(self):
        if not self.guide_points:
            self.status_lbl.config(text=f"Tidak ada file kandidat active sampling untuk {self.target_kel}.")
            return
        pt = self.guide_points[self.guide_idx % len(self.guide_points)]
        self.guide_idx = (self.guide_idx + 1) % len(self.guide_points)
        self.cx = float(pt["x_s"])
        self.cy = float(pt["y_s"])
        self.zoom = max(self.zoom, 2.0)
        self._refresh_buttons()
        self.redraw()
        self.status_lbl.config(
            text=f"Kandidat #{self.guide_idx}/{len(self.guide_points)}: prediksi={pt.get('pred_class','?')} | entropi={pt.get('entropy','?')}"
        )

    def undo_sample(self):
        for idx in range(len(self.samples) - 1, -1, -1):
            if self.samples[idx]["kelurahan"] == self.target_kel:
                self.samples.pop(idx)
                self.dirty = True
                self._refresh_buttons()
                self.redraw()
                return

    def save_samples(self):
        save_samples_csv(self.samples, SAMPLE_CSV)
        self.dirty = False
        self._refresh_buttons()
        self.status_lbl.config(text=f"Tersimpan {len(self.samples)} sampel ke {SAMPLE_CSV.name}!")

    def save_and_quit(self):
        if self.dirty:
            save_samples_csv(self.samples, SAMPLE_CSV)
            print(f"Selesai! {len(self.samples)} sampel disimpan ke {SAMPLE_CSV}")
        self.root.destroy()

    def on_key(self, event):
        ch = event.char
        step = 180.0 / max(self.zoom, 0.2)
        if len(ch) == 1 and ch in "12345678":
            self.set_class(int(ch))
        elif ch in ("z", "Z"):
            self.undo_sample()
        elif ch in ("x", "X"):
            self.delete_nearest_at_cursor()
        elif ch in ("s", "S"):
            self.save_samples()
        elif ch in ("r", "R"):
            self.reset_view()
        elif ch in ("h", "H"):
            self.show_dots.set(not self.show_dots.get())
            self.redraw()
        elif ch in ("n", "N"):
            self.jump_next_guide()
        elif ch in ("q", "Q") or event.keysym == "Escape":
            self.save_and_quit()
        elif ch in ("+", "="):
            self.adjust_zoom(1.25)
        elif ch in ("-", "_"):
            self.adjust_zoom(0.8)
        elif event.keysym == "Left" or ch in ("a", "A"):
            self.cx = float(np.clip(self.cx - step, 0, self.Ws))
            self.redraw()
        elif event.keysym == "Right" or ch in ("d", "D"):
            self.cx = float(np.clip(self.cx + step, 0, self.Ws))
            self.redraw()
        elif event.keysym == "Up" or ch in ("w", "W"):
            self.cy = float(np.clip(self.cy - step, 0, self.Hs))
            self.redraw()
        elif event.keysym == "Down":
            self.cy = float(np.clip(self.cy + step, 0, self.Hs))
            self.redraw()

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

        if self.show_guide.get() and self.guide_points:
            rg = max(6, int(round(6.0 * self.zoom)))
            for gp in self.guide_points:
                sx = (float(gp["x_s"]) - x0) * self.zoom
                sy = (float(gp["y_s"]) - y0) * self.zoom
                if 0 <= sx <= cw and 0 <= sy <= ch:
                    self.canvas.create_oval(sx - rg, sy - rg, sx + rg, sy + rg, outline="#22d3ee", width=2)

        if self.show_dots.get():
            r = max(4, int(round(3.5 * self.zoom)))
            for sp in self.samples:
                if sp["kelurahan"] != self.target_kel:
                    continue
                sx = (float(sp["x_s"]) - x0) * self.zoom
                sy = (float(sp["y_s"]) - y0) * self.zoom
                if 0 <= sx <= cw and 0 <= sy <= ch:
                    col = CLASSES[int(sp["class_id"])][1]
                    self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r, fill=col, outline="black", width=1.5)


def main():
    parser = argparse.ArgumentParser(description="Interactive Ground Truth Sampler (Tahap 08 ML)")
    parser.add_argument("--kelurahan", type=str, default="Duri Selatan", help="Kelurahan awal yang dibuka")
    parser.add_argument("--guide-csv", type=Path, default=None, help="Opsional CSV kandidat active sampling")
    parser.add_argument("--check", action="store_true", help="Validasi aset 11 kelurahan & CSV tanpa membuka GUI")
    args = parser.parse_args()

    if args.check:
        run_headless_check(SAMPLE_CSV)
        return

    import tkinter as tk
    root = tk.Tk()
    GroundTruthSamplerApp(root, initial_kel=args.kelurahan, guide_csv=args.guide_csv)
    root.mainloop()


if __name__ == "__main__":
    main()
