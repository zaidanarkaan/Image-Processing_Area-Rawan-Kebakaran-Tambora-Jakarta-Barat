# Panduan Pengayaan Ground Truth (`enriched_gt`) dengan OSM & Google Open Buildings

Dokumen ini menjelaskan cara membuat dan memperkaya data *ground truth* (**Hybrid `Exp 3B + Exp 3C`**) menggunakan poligon vektor **OpenStreetMap (OSM)** dan/atau **Google Open Buildings** di atas segmentasi *edge-aware* **MBI-Guided Felzenszwalb** (`Exp 3C`) + **Random Forest**.

---

## 1. Konsep Singkat & Kenapa Tidak Perlu Semua 11 Kelurahan

Citra `.jpg` dari Google Earth belum memiliki koordinat georeferensi (lat/lon). Untuk menempelkan poligon bangunan, jalan, kali, dan taman dari OSM / Google Open Buildings ke atas citra proyek, kita hanya membutuhkan **4–8 titik ikat (*Ground Control Points* / GCP)**.

Anda **TIDAK perlu** membuat GCP dan mengambil OSM untuk semua 11 kelurahan. Cukup lakukan pada **2–3 kelurahan perwakilan yang berbeda tingkat zoom (GSD)** untuk melatih 1 model Random Forest yang tahan terhadap perubahan skala:

| Kelompok GSD | Kelurahan Perwakilan | GSD | Status |
| :--- | :--- | :---: | :--- |
| **Halus** (`13,4–15,2 cm/px`) | **Duri Selatan** *(sudah ada 1.163 klik manual)* | `13,45 cm/px` | Wajib (sudah ada) |
| **Kasar** (`30,26 cm/px`) | **Tanah Sereal** | `30,26 cm/px` | Wajib (GCP & OSM sudah tersedia) |
| **Menengah** (`19,5–21,7 cm/px`) | **Pekojan** *(atau Angke / Roa Malaka)* | `20,95 cm/px` | Opsional (disarankan) |

Sisa 8–9 kelurahan lainnya cukup diprediksi otomatis saat inferensi penuh (`TARGET_KELURAHAN = None`).

---

## 2. Struktur File & Prasyarat

- **Skrip Utama:**
  - `experiments/gt_pick_gcp.py` — GUI interaktif untuk menandai titik GCP dan validasi RMSE homografi.
  - `experiments/gt_enrich_osm_openbuildings.py` — Unduh OSM / muat Open Buildings, cek alignment overlay, dan hasilkan *filtered weak ground truth*.
- **Output:**
  - `results/experiments/gcp/{KEL_SLUG}_gcp.json` — Koordinat GCP `(x_s, y_s, lat, lon)` dan `rmse_px`.
  - `results/experiments/enriched_gt/` — Data OSM JSON, gambar cek posisi overlay, laporan evaluasi, dan CSV *enriched ground truth*.
- **Prasyarat Input:** Pastikan Tahap `02`, `03`, `05`, dan `06` untuk kelurahan target sudah dijalankan (`results/02_ROI/`, `results/03_spatial_preparation/`, `results/05_enhanced/`, `results/06_structural_features/`).

---

## 3. Langkah Penggunaan

### Langkah 1 — Tandai 4–8 Titik GCP (`gt_pick_gcp.py`)

Jalankan perintah berikut (ganti `"Tanah Sereal"` dengan nama kelurahan yang diinginkan, misal `"Pekojan"`):

```bash
python3 experiments/gt_pick_gcp.py --kelurahan "Tanah Sereal"
```

**Kontrol GUI:**
- **Klik Kiri:** Pilih piksel persimpangan jalan yang tajam → tempel koordinat `"lat, lon"` hasil klik kanan Google Maps / Google Earth (contoh: `-6.15485, 106.80918`).
- **Drag Kanan / Tengah:** Geser peta (*Pan*).
- **Scroll Mouse / `+` `-`:** Zoom in / Zoom out.
- **`Z`:** Undo titik GCP terakhir.
- **`S`:** Simpan file GCP JSON.
- **`Q` / `Esc`:** Simpan & keluar.

**Tips agar GCP akurat (`RMSE < 5 px`):**
1. Pilih **6–8 titik** yang **menyebar di sudut utara, selatan, timur, barat, dan tengah** area kelurahan (jangan menumpuk di satu garis lurus atau satu pojok).
2. Pilih objek di permukaan tanah (pojok persimpangan jalan/jembatan), hindari ujung atap gedung tinggi yang miring karena perspektif.
3. Perhatikan nilai **RMSE** di status bar setelah titik ke-4; jika tiba-tiba melonjak besar setelah titik terakhir, tekan `Z` untuk menghapus titik salah klik tersebut.

**Validasi ulang file GCP secara headless:**
```bash
python3 experiments/gt_pick_gcp.py --kelurahan "Tanah Sereal" --gcp-json results/experiments/gcp/Tanah-Sereal_gcp.json --validate-only
```

---

### Langkah 2 — Unduh OSM & Verifikasi Alignment Overlay

Pastikan garis bangunan dan jalan OSM menempel tepat di atas citra sebelum menghasilkan label latih:

```bash
python3 experiments/gt_enrich_osm_openbuildings.py --kelurahan "Tanah Sereal" --gcp-json results/experiments/gcp/Tanah-Sereal_gcp.json --fetch-osm --check-alignment-only
```

Buka gambar hasil di `results/experiments/enriched_gt/{KEL_SLUG}_alignment_check.png`:
- **Kontur Merah:** Poligon bangunan (`building`)
- **Biru Cyan:** Jaringan jalan (`highway`)
- **Biru Tua:** Sungai / kali (`waterway` / `natural=water`)
- **Hijau:** Taman / area vegetasi (`landuse` / `leisure=park`)

Jika posisi garis sudah pas menempel pada jalan & atap di dalam area ROI, lanjutkan ke Langkah 3.

---

### Langkah 3 — Hasilkan Ground Truth Terfilter (`enriched_gt`)

Karena file `{KEL_SLUG}_osm.json` sudah terunduh dari Langkah 2, proses ekstraksi bisa dijalankan **secara offline** tanpa flag `--fetch-osm`:

**A. Menggunakan OSM saja:**
```bash
python3 experiments/gt_enrich_osm_openbuildings.py --kelurahan "Tanah Sereal" --gcp-json results/experiments/gcp/Tanah-Sereal_gcp.json --osm-json results/experiments/enriched_gt/Tanah-Sereal_osm.json
```

**B. Menggabungkan OSM + Google Open Buildings CSV (jika punya file CSV Open Buildings wilayah Jakarta Barat):**
```bash
python3 experiments/gt_enrich_osm_openbuildings.py --kelurahan "Tanah Sereal" --gcp-json results/experiments/gcp/Tanah-Sereal_gcp.json --osm-json results/experiments/enriched_gt/Tanah-Sereal_osm.json --open-buildings-csv path/ke/google_open_buildings.csv
```

**Opsi Parameter Tambahan:**
- `--conf-thresh 0.70` *(default `0.70`)*: Ambang probabilitas minimal *Teacher RF* agar segmen lemah diterima (naikkan ke `0.80` jika ingin lebih ketat).
- `--max-per-class 100` *(default `100`)*: Batas maksimal segmen tambahan per kelas supaya kelas mayoritas tidak mendominasi data latih.
- `--self-test`: Mode uji cepat tanpa file OSM eksternal untuk memverifikasi jalannya pipeline.

---

## 4. Penjelasan File Output di `results/experiments/enriched_gt/`

| File | Fungsi |
| :--- | :--- |
| `{KEL_SLUG}_osm.json` | Data vektor mentah OSM hasil unduhan Overpass API. |
| `{KEL_SLUG}_alignment_check.png` | Gambar verifikasi visual kecocokan posisi GCP terhadap vektor OSM/Open Buildings. |
| `{KEL_SLUG}_weak_gt_points.csv` | Daftar titik pusat segmen `(x_s, y_s)` baru yang lolos erosi masker & filter persetujuan *Teacher RF*. |
| `{KEL_SLUG}_eval_report.txt` | Laporan evaluasi 5-Fold CV (*Manual Only* vs *Hybrid 3B+3C*, jika kelurahan memiliki GT manual) dan jumlah titik per kelas. |
| `enriched_ground_truth_samples.csv` | Gabungan `ground_truth_samples.csv` manual + *filtered weak GT* siap pakai untuk pelatihan model. |

**Kolom Penting pada `enriched_ground_truth_samples.csv`:**
- `kelurahan`, `x_s`, `y_s`, `class_id`, `class_name` — kompatibel langsung dengan format `ground_truth_samples.csv` Tahap `08`.
- `source` — asal sampel (`manual` atau `osm` / `osm+open_buildings`).
- `sample_weight` — bobot latih untuk `RandomForestClassifier.fit(..., sample_weight=...)`: **`1.0`** untuk klik manual, **`0.4`** untuk label lemah terfilter agar tidak mengalahkan akurasi label manusia.

---

## 5. Pemecahan Masalah (Troubleshooting)

1. **`RMSE` GCP Besar (`> 10 px`) atau Alignment Melenceng:**
   - Periksa hasil `--validate-only` pada bagian `Error/titik`. Jika ada 1 titik bernilai puluhan/ratusan piksel (outlier salah klik atau salah tempel koordinat), hapus titik tersebut di JSON GCP dan jalankan `--validate-only` ulang.
2. **Error Server Overpass API / Respons Kosong (`0` elemen):**
   - Skrip otomatis mencoba 3 *mirror* (`overpass.kumi.systems`, `maps.mail.ru`, `overpass-api.de`). Jika semuanya sedang padat/timeout, tunggu 1–2 menit lalu jalankan ulang perintah Langkah 2 (atau uji ulang dengan koneksi jaringan berbeda).
3. **Koordinat `lat, lon` Tertukar:**
   - Untuk wilayah Jakarta Barat (Tambora), lintang (**`lat`**) bernilai negatif sekitar **`-6.14` s.d. `-6.16`** dan bujur (**`lon`**) positif sekitar **`106.79` s.d. `106.82`**. GUI `gt_pick_gcp.py` otomatis mendeteksi dan menawarkan penukaran jika angka tampak terbalik.
