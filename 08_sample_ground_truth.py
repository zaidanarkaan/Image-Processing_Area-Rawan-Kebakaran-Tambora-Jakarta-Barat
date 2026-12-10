"""
Alat Bantu Interaktif Pengambilan Sampel Ground Truth (Tahap 08 - OBIA + Machine Learning)
Menggunakan Tkinter + Pillow (tidak bergantung pada OpenCV HighGUI).

Kontrol:
  - Klik tombol kelas atau tekan tombol 1..8 : Pilih kelas objek
  - Klik Kiri pada citra                      : Tambah titik sampel (skala 0.5x)
  - Drag Kanan / Tengah                      : Geser peta (Pan)
  - Scroll Mouse / tombol +/-                : Zoom in / Zoom out
  - Tombol Z atau tombol Undo                : Hapus titik terakhir
  - Tombol S atau tombol Simpan              : Simpan ke CSV
"""

from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

BASE_DIR = Path(__file__).resolve().parent
ENHANCED_DIR = BASE_DIR / "results" / "05_enhanced"
ROI_DIR = BASE_DIR / "results" / "02_ROI"
OUT_DIR = BASE_DIR / "results" / "08_ml_object_detection"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_KEL = "Duri Selatan"
KEL_SLUG = TARGET_KEL.replace(" ", "-")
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


class GroundTruthSamplerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"Ground Truth Sampler - {TARGET_KEL} (Tahap 08 ML)")
        self.root.geometry("1280x820")

        img_path = ENHANCED_DIR / f"{KEL_SLUG}_enhanced.jpg"
        mask_path = ROI_DIR / f"{KEL_SLUG}_mask.png"
        if not img_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Input tidak ditemukan: {img_path} / {mask_path}")

        bgr_full = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask_full = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        H, W = bgr_full.shape[:2]
        self.Hs, self.Ws = int(H * SCALE), int(W * SCALE)
        bgr_s = cv2.resize(bgr_full, (self.Ws, self.Hs), interpolation=cv2.INTER_AREA)
        self.rgb_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2RGB)
        self.roi_s = cv2.resize((mask_full > 0).astype(np.uint8), (self.Ws, self.Hs), interpolation=cv2.INTER_NEAREST) > 0
        self.pil_img = Image.fromarray(self.rgb_s)

        self.samples = []
        if SAMPLE_CSV.exists():
            self.samples = pd.read_csv(SAMPLE_CSV).to_dict("records")

        self.active_cls = 1
        self.zoom = 0.45
        self.cx = self.Ws / 2.0
        self.cy = self.Hs / 2.0
        self.pan_start = None
        self.photo = None

        self._build_ui()
        self.root.after(80, self.redraw)
        self.root.protocol("WM_DELETE_WINDOW", self.save_and_quit)

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#1e1e1e", padx=6, pady=6)
        top.pack(side=tk.TOP, fill=tk.X)

        self.cls_buttons = {}
        for cid, (cname, hexcol) in CLASSES.items():
            btn = tk.Button(
                top, text=f"[{cid}] {cname} (0)", bg="#2d2d2d", fg="white",
                activebackground="#444", relief=tk.RAISED, bd=2, padx=6, pady=3,
                command=lambda c=cid: self.set_class(c)
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.cls_buttons[cid] = btn

        ctrl = tk.Frame(self.root, bg="#252526", padx=6, pady=4)
        ctrl.pack(side=tk.TOP, fill=tk.X)
        self.status_lbl = tk.Label(ctrl, text="", bg="#252526", fg="#dcdcdc", font=("Segoe UI", 10, "bold"))
        self.status_lbl.pack(side=tk.LEFT, padx=6)

        tk.Button(ctrl, text="Simpan & Keluar (Q)", bg="#0e639c", fg="white", padx=8, command=self.save_and_quit).pack(side=tk.RIGHT, padx=3)
        tk.Button(ctrl, text="Simpan (S)", bg="#2e7d32", fg="white", padx=8, command=self.save_samples).pack(side=tk.RIGHT, padx=3)
        tk.Button(ctrl, text="Undo (Z)", bg="#8c4a00", fg="white", padx=8, command=self.undo_sample).pack(side=tk.RIGHT, padx=3)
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
        self._refresh_buttons()

    def set_class(self, cid: int):
        self.active_cls = cid
        self._refresh_buttons()

    def _refresh_buttons(self):
        counts = {k: 0 for k in CLASSES}
        for sp in self.samples:
            cid = int(sp["class_id"])
            counts[cid] = counts.get(cid, 0) + 1
        for cid, (cname, hexcol) in CLASSES.items():
            btn = self.cls_buttons[cid]
            is_act = (cid == self.active_cls)
            btn.config(
                text=f"[{cid}] {cname} ({counts[cid]})",
                bg=hexcol if is_act else "#2d2d2d",
                fg="black" if (is_act and cid in (2, 4, 7)) else "white",
                relief=tk.SUNKEN if is_act else tk.RAISED,
            )
        cname, _ = CLASSES[self.active_cls]
        self.status_lbl.config(
            text=f"Kelas Aktif: [{self.active_cls}] {cname} | Total Sampel: {len(self.samples)} | Zoom: {self.zoom:.2f}x | Klik Kiri: Tandai | Drag Kanan: Geser | Scroll: Zoom"
        )

    def screen_to_img(self, sx: float, sy: float):
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        x0 = self.cx - (cw / 2.0) / self.zoom
        y0 = self.cy - (ch / 2.0) / self.zoom
        return int(round(x0 + sx / self.zoom)), int(round(y0 + sy / self.zoom))

    def on_left_click(self, event):
        ix, iy = self.screen_to_img(event.x, event.y)
        if 0 <= ix < self.Ws and 0 <= iy < self.Hs and self.roi_s[iy, ix]:
            self.samples.append({
                "kelurahan": TARGET_KEL,
                "x_s": ix,
                "y_s": iy,
                "class_id": self.active_cls,
                "class_name": CLASSES[self.active_cls][0],
            })
            self._refresh_buttons()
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
        self._refresh_buttons()
        self.redraw()

    def on_wheel(self, event):
        factor = 1.25 if event.delta > 0 else 0.8
        self.adjust_zoom(factor)

    def undo_sample(self):
        if self.samples:
            self.samples.pop()
            self._refresh_buttons()
            self.redraw()

    def save_samples(self):
        pd.DataFrame(self.samples).to_csv(SAMPLE_CSV, index=False)
        self.status_lbl.config(text=f"Tersimpan {len(self.samples)} sampel ke {SAMPLE_CSV.name}!")

    def save_and_quit(self):
        if self.samples:
            pd.DataFrame(self.samples).to_csv(SAMPLE_CSV, index=False)
            print(f"Selesai! {len(self.samples)} sampel disimpan ke {SAMPLE_CSV}")
        self.root.destroy()

    def on_key(self, event):
        ch = event.char
        if ch in "12345678":
            self.set_class(int(ch))
        elif ch in ("z", "Z"):
            self.undo_sample()
        elif ch in ("s", "S"):
            self.save_samples()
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

        # Crop wilayah yang terlihat lalu resize agar sangat ringan
        ix1 = max(0, int(np.floor(x0)))
        iy1 = max(0, int(np.floor(y0)))
        ix2 = min(self.Ws, int(np.ceil(x0 + zw)))
        iy2 = min(self.Hs, int(np.ceil(y0 + zh)))

        self.canvas.delete("all")
        if ix2 > ix1 and iy2 > iy1:
            crop = self.pil_img.crop((ix1, iy1, ix2, iy2))
            dw = max(1, int(round((ix2 - ix1) * self.zoom)))
            dh = max(1, int(round((iy2 - iy1) * self.zoom)))
            resized = crop.resize((dw, dh), Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(resized)
            ox = int(round((ix1 - x0) * self.zoom))
            oy = int(round((iy1 - y0) * self.zoom))
            self.canvas.create_image(ox, oy, anchor=tk.NW, image=self.photo)

        # Gambar titik sampel
        r = max(4, int(round(3.5 * self.zoom)))
        for sp in self.samples:
            if sp["kelurahan"] != TARGET_KEL:
                continue
            sx = (sp["x_s"] - x0) * self.zoom
            sy = (sp["y_s"] - y0) * self.zoom
            if 0 <= sx <= cw and 0 <= sy <= ch:
                col = CLASSES[int(sp["class_id"])][1]
                self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r, fill=col, outline="black", width=1.5)


def main():
    root = tk.Tk()
    GroundTruthSamplerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
