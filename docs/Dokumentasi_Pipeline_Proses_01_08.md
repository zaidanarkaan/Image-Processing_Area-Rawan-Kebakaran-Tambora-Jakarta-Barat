# Dokumentasi Pipeline & Audit Metodologi (Proses 01–08)
**Proyek:** Analisis Kerawanan dan Potensi Penyebaran Kebakaran Berbasis Citra Satelit  
**Wilayah Studi:** Kawasan Permukiman Padat Kecamatan Tambora, Jakarta Barat (11 Kelurahan)  
**Dataset Utama:** 11 Citra RGB Google Earth (`dataset/raw/*.jpg`, resolusi `8192 × 5372 px` / ~44,01 MP, format 8-bit `uint8`)  
**Cakupan Audit:** Commit `6e8bbaa` (*Proses 08: OBIA + Random Forest*), seluruh notebook `01`–`08`, skrip `08_sample_ground_truth.py`, dan artefak keluaran di `results/`

---

## 1. Ringkasan Eksekutif & Arsitektur Pipeline

Proyek ini membangun alur pengolahan citra digital (*digital image processing*) dari hulu ke hilir untuk memetakan tingkat kerawanan kebakaran di 11 kelurahan Kecamatan Tambora. Pipeline dibagi menjadi empat fase utama:
1. **Image Preparation & Kalibrasi Spasial (`01`–`04`)**: Verifikasi kualitas citra mentah, isolasi poligon wilayah administrasi kelurahan, kalibrasi resolusi fisik (*Ground Sampling Distance* / GSD), dan partisi grid mikro $50\text{ m} \times 50\text{ m}$ sesuai jangkauan operasional selang pemadam kebakaran.
2. **Image Enhancement (`05`)**: Peningkatan kontras adaptif pada ruang warna perseptual CIELAB, peredaman derau berbasis tepi, dan penajaman batas atap–gang sempit.
3. **Ekstraksi Fitur Struktural & Zonasi Kerawanan Berbasis Aturan (`06`–`07`)**: Ekstraksi jaringan jalan raya, lembah gang/celah antaratap, klasifikasi penutup lahan 5 kelas, serta skoring dan deteksi klaster zona merah di **2.422 grid mikro**.
4. **Klasifikasi Material Atap Berbasis OBIA + Machine Learning (`08`)**: Segmentasi *superpixel* SLIC dan klasifikasi **Random Forest** untuk membedakan 4 material atap (`Atap_Genteng`, `Atap_Seng_Cerah`, `Atap_Seng_Karat`, `Atap_Asbes_Beton`) beserta 4 objek lingkungan pendukung (saat ini baru dijalankan pada kelurahan pilot **Duri Selatan**).

### Diagram Alur Ketergantungan Antar-Proses (`01` → `08`)

```text
dataset/raw/*.jpg (11 Citra RGB 8192x5372)
  ├──► [01] Image Quality Assessment ──► results/01_quality_assessment/ (baseline metrik)
  └──► [02] ROI Polygon Masking ────────► results/02_ROI/{kel}_ROI.jpg, _mask.png, roi_summary.csv
         │
         ├──► [03] Geometric & Spatial Prep (+ Luas BPS) ──► spatial_calibration.csv (GSD m/px)
         │      │
         │      └──► [04] Spatial Grid Partitioning ───────► grid_index.csv (2.422 grid 50m x 50m)
         │
         └──► [05] Image Enhancement (CLAHE LAB + Bilateral + Unsharp) ──► results/05_enhanced/*_enhanced.jpg
                │
                ├──► [06] Structural Extraction (0.5x) ──► _bilateral_smooth.png, _blackhat_valley.npy,
                │      │                                   _sato_tubeness.npy, _road_tubeness.npy
                │      │
                │      ├──► [07] Landcover (5 Kelas) & Fire Risk Zonation (+ [02], [03], [04])
                │      │         ──► results/07_classification_and_zonation/ (11 kelurahan)
                │      │
                │      └──► [08] OBIA (SLIC) + Random Forest Material Atap (+ [05], [02], [03], Ground Truth)
                │                ──► results/08_ml_object_detection/ (pilot: Duri Selatan)
```

### Tabel Ringkasan Cepat Proses `01`–`08`

| Proses | Notebook / Skrip | Tujuan Utama | Metode & Algoritma Kunci | Output Utama | Cakupan Saat Ini |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | `01_image_quality_assessment.ipynb` | Audit objektif kualitas citra mentah | Statistik RGB/Grayscale/HSV/CIELAB, $P_1$–$P_{99}$, Shannon Entropy | `quality_summary.csv`, grafik IQA & komparasi | 11 Kelurahan |
| **02** | `02_roi_polygon_masking.ipynb` | Isolasi area resmi kelurahan dari garis kuning | HSV Thresholding, Morph Closing $15\times 15$, Two-Way Flood Fill, Hadamard Masking | `{kel}_ROI.jpg`, `{kel}_mask.png`, `roi_summary.csv` | 11 Kelurahan |
| **03** | `03_geometric_spatial_preparation.ipynb` | Konversi satuan piksel ke meter riil (GSD) | Kalibrasi luas resmi BPS Jakarta Barat vs piksel ROI, Scale Bar kartografi | `spatial_calibration.csv`, grafik GSD & scale bar | 11 Kelurahan |
| **04** | `04_spatial_grid_partitioning.ipynb` | Membagi kelurahan menjadi unit mikro taktis | Regular Square Tessellation ($50\text{ m}\times 50\text{ m}$), filter cakupan $C \ge 0.30$ | `grid_index.csv` (2.422 grid), `{kel}_grid_overlay.jpg` | 11 Kelurahan |
| **05** | `05_image_enhancement.ipynb` | Mengangkat detail gang gelap & menajamkan tepi | CLAHE pada kanal $L^*$ CIELAB, Bilateral Filter, Unsharp Masking | `{kel}_enhanced.jpg`, `enhancement_metrics.csv` | 11 Kelurahan |
| **06** | `06_feature_denoising_and_structural_extraction.ipynb` | Ekstraksi fitur koridor jalan & celah lembah | Bilateral Smooth, Black-Hat Valley, ExG, 12-Dir Line Opening, Collinear Linking, Sato | `_bilateral_smooth.png`, `_.npy` (Black-Hat, Road, Sato) | 11 Kelurahan |
| **07** | `07_landcover_classification_and_risk_zonation.ipynb` | Klasifikasi 5 kelas & zonasi kerawanan blok | Rule-based (ExG, HSV, Otsu, Black-Hat, Watershed), EDT jarak jalan/air, klaster 8-conn | `tambora_zonasi_blok_kerawanan_all.csv`, peta zonasi | 11 Kelurahan |
| **08** | `08_building_detection_and_identification.ipynb` + `08_sample_ground_truth.py` | Klasifikasi material atap & objek lingkungan (8 kelas) | GUI Tkinter Ground Truth, SLIC Superpixel (21 fitur), Random Forest (200 trees), filter topologi | `ground_truth_samples.csv`, `ml_evaluation_report.txt`, `Duri-Selatan_ml_material_map.png` | 1 Kelurahan (Duri Selatan) |

---

## 2. Rincian Implementasi Setiap Proses (`01`–`08`)

### Proses 01 — Image Quality Assessment (`01_image_quality_assessment.ipynb`)
- **Input:** `dataset/raw/*.jpg` (11 citra Google Earth)
- **Output:** `results/01_quality_assessment/quality_summary.csv`, `*_assessment.png`, `tambora_comparative_metrics.png`
- **Tujuan:** Memeriksa kelengkapan dan karakteristik radiometrik dataset mentah secara *non-destructive* sebagai dasar pemilihan teknik *enhancement* pada Tahap `05`.
- **Metode & Parameter Kunci:**
  1. **Dataset Discovery:** Verifikasi resolusi, jumlah kanal, tipe data, dan ukuran file fisik.
  2. **Analisis Multi-Ruang Warna:** Konversi citra BGR ke RGB, Grayscale, HSV, dan CIE $L^*a^*b^*$.
  3. **Metrik Statistik & Informasi:**
     - Intensitas rata-rata ($\mu$) untuk mendeteksi *over/underexposure*.
     - Deviasi standar ($\sigma$) sebagai ukuran kontras global.
     - Persentil dinamis $P_1$ dan $P_{99}$ untuk mendeteksi *saturation clipping* tanpa bias *outlier*.
     - **Shannon Entropy ($H$):** $H = -\sum_{i=0}^{255} p(i)\log_2 p(i)$ untuk mengukur kompleksitas tekstur permukiman.
- **Hasil Kuantitatif Aktual:**
  - Seluruh 11 citra terverifikasi identik secara geometris: **`8192 × 5372 px`** (~44,01 MP), **3 kanal RGB**, tipe **`uint8`**, ukuran file **15,17–21,59 MB** (`15.532,53`–`22.109,06 KB`).
  - Rentang Mean Intensity ($\mu$): **`110.01`** (Jembatan Besi) hingga **`121.04`** (Tanah Sereal); Std Dev ($\sigma$): **`48.91`** (Angke) hingga **`54.19`** (Duri Selatan).
  - Rentang $P_{01}$ (`2.0`–`11.0`) dan $P_{99}$ (`230.0`–`239.0`) membuktikan tidak ada *clipping* ekstrem.
  - Nilai Shannon Entropy sangat tinggi di seluruh kelurahan: **`7.5987`** (Angke) hingga **`7.7274`** (Duri Selatan) bit/px (skala maksimal 8,0), mencerminkan tekstur atap yang sangat heterogen. Rata-rata kanal Red (`111.83`–`124.80`) konsisten lebih tinggi daripada Green (`109.27`–`119.61`) dan Blue (`109.07`–`118.55`).

---

### Proses 02 — Ekstraksi Region of Interest & Polygon Masking (`02_roi_polygon_masking.ipynb`)
- **Input:** `dataset/raw/*.jpg`
- **Output:** `results/02_ROI/{kel}_ROI.jpg`, `{kel}_mask.png`, `Duri-Selatan_pipeline_comparison.png`, `tambora_all_11_roi_gallery.png`, `roi_summary.csv`
- **Tujuan:** Mengisolasi wilayah administrasi resmi tiap kelurahan menggunakan garis batas kuning bawaan Google Earth agar area kelurahan tetangga, kanal luar, atau kanvas kosong tidak membiaskan perhitungan kepadatan.
- **Metode & Parameter Kunci:**
  1. **Segmentasi Batas Kuning pada HSV:** `lower_yellow = [16, 70, 130]`, `upper_yellow = [38, 255, 255]` (skala OpenCV $H \in [0,180]$) untuk mencegah tertukar dengan atap genteng/seng pada ruang RGB.
  2. **Morphological Gap Closing:** Elemen struktur elips $15 \times 15$ px dengan `MORPH_CLOSE` (2 iterasi) diikuti `dilate` (1 iterasi) untuk menambal garis yang terputus oleh teks label atau jalan raya.
  3. **Topological Two-Way Flood-Fill (Gonzalez & Woods):** Inversi batas → `floodFill` dari titik luar `(0, 0)` bernilai `0` (mengeliminasi eksterior) → *flood-fill* kedua pada salinan dari `(0, 0)` bernilai `255` + inversi untuk mendeteksi lubang hitam internal (atap/terpal kuning di dalam kelurahan) → penggabungan logika `OR` (`flood | im_floodfill_inv`) → pengambilan kontur eksternal terbesar (`RETR_EXTERNAL`) + `cv2.drawContours(..., thickness=cv2.FILLED)` untuk menjamin poligon 100% solid.
  4. **Binary Masking (*Hadamard Product*):** `cv2.bitwise_and` guna menolkan seluruh piksel di luar batas kelurahan.
- **Hasil Kuantitatif Aktual:**
  - Seluruh 11 kelurahan berhasil diisolasi tanpa kebocoran batas (*zero boundary leakage*).
  - Proporsi area ROI efektif sangat bervariasi: tertinggi di **Duri Selatan (`66.58%` / `29.298.946 px`)** dan **Duri Utara (`65.37%`)**, serta terendah di **Roa Malaka (`25.65%`)** dan **Tanah Sereal (`15.38%` / `6.769.168 px`)**. Artinya, proses ini menyaring **`33.42%` hingga `84.62%`** piksel latar belakang luar yang dapat mendistorsi analisis kebakaran.

---

### Proses 03 — Geometric and Spatial Preparation / Kalibrasi GSD (`03_geometric_spatial_preparation.ipynb`)
- **Input:** `results/02_ROI/roi_summary.csv` dan data luas resmi daratan BPS (*Kecamatan Tambora Dalam Angka 2024* / Satu Data Jakarta)
- **Output:** `results/03_spatial_preparation/spatial_calibration.csv`, `tambora_gsd_calibration_chart.png`, `Duri-Selatan_with_ScaleBar.jpg`
- **Tujuan:** Menghubungkan koordinat piksel dengan satuan meter nyata karena ke-11 citra diunduh dari Google Earth pada ketinggian zoom (*eye altitude*) yang berbeda-beda sesuai luas wilayah kelurahan.
- **Metode & Parameter Kunci:**
  1. **Kalkulasi Analitik *Ground Sampling Distance* (GSD):**
     $$\text{GSD} = \sqrt{\frac{A_{\text{BPS}}\ (\text{m}^2)}{N_{\text{ROI}}\ (\text{piksel})}}$$
     dengan luas resmi berkisar dari $0.28\text{ km}^2$ (Tambora) hingga $0.80\text{ km}^2$ (Angke).
  2. **Normalisasi Dimensi Grid Fisik $50\text{ m} \times 50\text{ m}$:** Menghitung ukuran sisi grid dalam piksel secara dinamis per kelurahan (`grid_50m_dim_px = round(50.0 / gsd_m)`).
  3. **Mistar Skala Kartografi:** Fungsi `draw_cartographic_scale_bar` untuk membubuhkan mistar skala meter akurat di pojok citra.
- **Hasil Kuantitatif Aktual:**

| Kelurahan | Piksel ROI ($N_{\text{ROI}}$) | Luas BPS ($\text{km}^2$) | GSD ($\text{cm/px}$) | Dimensi Grid $50\text{ m}$ ($\text{px}$) |
| :--- | ---: | ---: | ---: | ---: |
| **Angke** | 21.103.764 | 0,80 | 19,47 | 257 |
| **Duri Selatan** | 29.298.946 | 0,53 | 13,45 | 372 |
| **Duri Utara** | 28.768.842 | 0,52 | 13,44 | 372 |
| **Jembatan Besi** | 24.410.426 | 0,55 | 15,01 | 333 |
| **Jembatan Lima** | 20.061.611 | 0,45 | 14,98 | 334 |
| **Kali Anyar** | 13.913.887 | 0,32 | 15,17 | 330 |
| **Krendang** | 17.895.359 | 0,33 | 13,58 | 368 |
| **Pekojan** | 17.763.746 | 0,78 | 20,95 | 239 |
| **Roa Malaka** | 11.285.977 | 0,53 | 21,67 | 231 |
| **Tambora** | 15.110.130 | 0,28 | 13,61 | 367 |
| **Tanah Sereal** | 6.769.168 | 0,62 | 30,26 | 165 |

Terlihat disparitas skala lebih dari 2 kali lipat antara **Duri Utara (`13.44 cm/px`)** dan **Tanah Sereal (`30.26 cm/px`)**. Tanpa tahap ini, ukuran grid tetap dalam piksel akan mewakili luasan fisik yang jauh berbeda antar-kelurahan.

---

### Proses 04 — Spatial Grid Partitioning (`04_spatial_grid_partitioning.ipynb`)
- **Input:** `spatial_calibration.csv` (`03`), `{kel}_mask.png`, dan `{kel}_ROI.jpg` (`02`)
- **Output:** `results/04_grid_partitioning/grid_index.csv`, `{kel}_grid_overlay.jpg`, `tambora_grid_distribution_chart.png`, `sample_DUR_SEL_G050.jpg`
- **Tujuan:** Memecah analisis kelurahan dari skala global menjadi ratusan zona mikro independen berukuran identik **$50\text{ m} \times 50\text{ m}$ ($2.500\text{ m}^2$)**—sebanding dengan jangkauan taktis 2 rol selang pemadam kebakaran (20–30 m/rol) ditambah pancaran *nozzle*.
- **Metode & Parameter Kunci:**
  1. **Regular Square Tessellation:** Pemotongan kisi di dalam *bounding box* mask ROI menggunakan langkah `grid_50m_dim_px` spesifik tiap kelurahan.
  2. **Coverage Ratio Filter:** Hanya sel grid dengan proporsi piksel interior $C \ge 0.30$ (30%) yang dipertahankan agar sel di tepi luar batas tidak menjadi *noise*.
  3. **Spatial Primary Key:** Penomoran unik `<KODE_KEL>_G<3-digit>` (contoh: `DUR_SEL_G001` s.d. `DUR_SEL_G225`).
- **Hasil Kuantitatif Aktual:**
  - Terbentuk total **`2.422` unit sel grid mikro** di Kecamatan Tambora: Angke (`334`), Pekojan (`323`), Tanah Sereal (`273`), Jembatan Besi (`234`), Duri Selatan (`225`), Roa Malaka (`221`), Duri Utara (`220`), Jembatan Lima (`190`), Krendang (`144`), Kali Anyar (`137`), dan Tambora (`121`).

---

### Proses 05 — Image Enhancement (`05_image_enhancement.ipynb`)
- **Input:** `results/02_ROI/{kel}_ROI.jpg` dan `{kel}_mask.png`
- **Output:** `results/05_enhanced/{kel}_enhanced.jpg`, `enhancement_metrics.csv`, `Duri-Selatan_enhancement_stages_micro.png`, `Duri-Selatan_before_after_comparison.png`, `tambora_sharpness_comparison.png`
- **Tujuan:** Mengatasi tiga kendala optik citra Tambora: (1) bayangan gang sempit $1\text{–}2\text{ m}$ yang sangat gelap, (2) silau atap seng baru vs seng berkarat kusam, dan (3) artefak derau kompresi JPEG.
- **Metode & Parameter Kunci (`enhance_satellite_image`):**
  1. **CLAHE pada Kanal $L^*$ CIE-LAB:** `clipLimit = 2.5`, `tileGridSize = (8, 8)`. Hanya kanal luminansi $L^*$ yang diekualisasi, sementara $a^*$ dan $b^*$ dipertahankan utuh agar warna alami atap dan vegetasi tidak mengalami *color cast*.
  2. **Bilateral Filtering (*Edge-Preserving Smoothing*):** `d = 7`, `sigmaColor = 50.0`, `sigmaSpace = 50.0` untuk meredam derau permukaan atap tanpa mengaburkan tepi batas bangunan–jalan.
  3. **Unsharp Masking:** $I_{\text{sharp}} = I + 0.4 \cdot (I - G_{\sigma=2.0} * I)$ untuk mempertegas bubungan atap dan koridor gang, kemudian di-mask ulang dengan `{kel}_mask.png`.
- **Hasil Kuantitatif Aktual (`enhancement_metrics.csv`):**
  - **Ketajaman Tepi (Variansi Laplacian $\sigma_{\text{Lap}}^2$):** Meningkat drastis di seluruh 11 kelurahan sebesar **`+257.8%`** (Tanah Sereal: `1285.58 → 4600.09`) hingga **`+432.7%`** (Kali Anyar: `361.02 → 1923.08`).
  - **Rentang Kontras ($\sigma$):** Meningkat dari kisaran **`49.01–53.38`** menjadi **`69.66–73.24`**.
  - **Shannon Entropy ($H$):** Meningkat dari **`7.5266–7.7276`** menjadi **`7.9658–7.9862` bit/px** tanpa kehilangan informasi saturasi.

---

### Proses 06 — Feature Denoising & Structural Extraction (`06_feature_denoising_and_structural_extraction.ipynb`)
- **Input:** `{kel}_enhanced.jpg` (`05`), `{kel}_mask.png` (`02`), `spatial_calibration.csv` (`03`)
- **Output:** `results/06_structural_features/{kel}_bilateral_smooth.png`, `{kel}_blackhat_valley.npy`, `{kel}_sato_tubeness.npy`, `{kel}_road_tubeness.npy`, `{kel}_preview_features.png`, `structural_features_summary.csv`
- **Tujuan:** Mengekstrak fitur struktural jalan raya, gang/celah lembah antaratap, dan citra halus berbasis tepi pada skala kerja **`0.5x`** (`4096 × 2686 px`) sebelum dikonsumsi oleh klasifikasi aturan (`07`) dan Machine Learning (`08`).
- **Metode & Parameter Kunci:**
  1. **Bilateral Smoothing:** `cv2.bilateralFilter(bgr_s, d=9, sigmaColor=55, sigmaSpace=55)` menghasilkan `{kel}_bilateral_smooth.png`.
  2. **Morphological Black-Hat Valley (`{kel}_blackhat_valley.npy`):** Operasi `cv2.MORPH_BLACKHAT` pada kanal $L^*$ CIELAB menggunakan elemen struktur elips adaptif GSD selebar $\approx 11\text{ m}$ (`k_bh = max(9, round(11.0 / gsd_s) | 1)`, menghasilkan kernel `19`–`41 px`) untuk menonjolkan koridor lembah gelap (jalan berbayang, gang sempit, celah antar-atap).
  3. **Ekstraksi Jaringan Jalan Kontinu (`{kel}_road_tubeness.npy`):**
     - Eliminasi vegetasi via *Excess Green* (`exg_s = 2G - R - B > 0.035`) + HSV hijau (`25 <= H <= 95, S > 30`).
     - Deteksi kandidat aspal dengan 2 *swatch* kalibrasi: **Swatch 1** (aspal/beton terang-sedang: `42 <= L <= 155, chroma < 10.5, std < 24, (blackhat >= 10 | L <= 90)`) dan **Swatch 2** (jalan bayangan: `12 <= L < 48, chroma < 12.5, std < 24`).
     - Morphological Closing $3\times 3$ + Opening elips minimal lebar jalan `1.4 m` + **12-Direction Line Morphological Opening** ($\theta = 0^\circ, 15^\circ, \dots, 165^\circ$, panjang garis $\approx 10\text{ m}$ / `17`–`37 px`).
     - Pemfilteran komponen atap kotak via `distance_transform_edt` + `regionprops` (`intensity_max <= 7.0 m`, panjang & rasio aspek/soliditas/eksentrisitas).
     - **Skeletonization & Collinear Endpoint Linking:** Membangun `cKDTree` pada ujung *skeleton* untuk menyambungkan jalan yang terputus bayangan/pohon/kendaraan (jarak maks `28 m`, kelurusan arah $\cos \ge 0.80$, konsistensi `chroma < 12.5` minimal 60%), didilasi `2.8 m`, lalu difilter panjang akhir $\ge 35\text{ m}$.
  4. **Sato Tubeness (`{kel}_sato_tubeness.npy`):** Filter *tubeness/ridge* multi-skala `skimage.filters.sato(bh_norm, sigmas=range(1, 5), black_ridges=False)` pada Black-Hat Valley.
- **Hasil Kuantitatif Aktual:**
  - Jalan raya utama yang terekstrak mencakup **`1.40%`** (Tanah Sereal) hingga **`2.64%`** (Duri Selatan) dari total luas ROI, dengan waktu komputasi **`25.3–33.0 detik`** per kelurahan.

---

### Proses 07 — Land Cover Classification & Fire Risk Zonation (`07_landcover_classification_and_risk_zonation.ipynb`)
- **Input:** `{kel}_ROI.jpg` & `_mask.png` (`02`), `spatial_calibration.csv` (`03`), `grid_index.csv` (`04`), serta `_bilateral_smooth.png`, `_blackhat_valley.npy`, dan `_road_tubeness.npy` (`06`)
- **Output:** `results/07_classification_and_zonation/{kel}_penutup_lahan.png`, `{kel}_peta_zonasi_kerawanan.png`, `{kel}_zonasi_blok_kerawanan.csv`, `tambora_zonasi_blok_kerawanan_all.csv`, `ringkasan_penutup_lahan.csv`, `ringkasan_zonasi_lintas_kelurahan.csv`
- **Tujuan:** Memetakan 5 kelas penutup lahan pada seluruh 11 kelurahan, menghitung indeks risiko kebakaran per grid $50\text{ m} \times 50\text{ m}$, serta mendeteksi klaster blok zona merah.
- **Metode & Parameter Kunci:**
  1. **Klasifikasi Penutup Lahan 5 Kelas (*Rule-Based* + Morfologi, skala `0.5x` lalu di-upsample ke resolusi penuh):**
     - **Vegetasi (`0`):** `ExG > 0.035` dan HSV hijau (`25 <= H <= 95, S > 30`) pada RGB pre-CLAHE (`_ROI.jpg`), dirapikan dengan Opening $3\times 3$ dan Closing $5\times 5$.
     - **Jalan (`1`):** `road_tubeness > 0.5` di luar vegetasi.
     - **Air / Kali (`3`):** Permukaan gelap-keruh sangat halus (`std < 10.5`, `L < 115.0`, `ExG <= 0.02`) dengan luas komponen kontinu $\ge 250\text{ m}^2$.
     - **Gang & Bayangan (`4`):** Kombinasi ambang gelap **2-Level Otsu** pada grayscale pre-CLAHE dan `blackhat_valley >= persentil ke-75`.
     - **Bangunan / Atap (`2`):** Sisa piksel ROI, disegmentasi menjadi unit atap via EDT + Gaussian Blur ($\sigma=1.5$) + `h_maxima(3.0)` + `watershed` (luas objek $\ge 5\text{ m}^2$) untuk menghitung `roof_count` per grid.
  2. **Agregasi Fitur & Skoring Risiko per Grid (`2.422` blok):**
     - Menghitung proporsi tiap kelas (`roof`, `road`, `veg`, `water`, `shadow`), rata-rata `valley`, `roof_count`, serta median jarak Euclidean ke jalan (`dist_road_m`) dan ke air (`dist_water_m`).
     - **Formula Skor Kerawanan:**
       $$\text{score} = 0.45\cdot\text{roof} + 0.15\cdot\text{valley}_n + 0.20\cdot\text{clip}\left(\frac{\text{dist\_road\_m}}{100}, 0, 1\right) + 0.10\cdot\text{clip}\left(\frac{\text{dist\_water\_m}}{100}, 0, 1\right) - 0.10\cdot\text{veg}$$
  3. **Zonasi 4 Tingkat & Deteksi Klaster Zona Merah (`flag_adjacent_hotspots`):**
     - **Kelas 4 — Rendah:** `(dist_road_m <= 25 m & roof < 0.72)` atau `roof < 0.40`.
     - **Kelas 1 (Rawan Ekstrem — Klaster Padat) vs Kelas 2 (Rawan Tinggi — Padat Terisolasi):** Blok dengan `roof >= 0.65`, `dist_road_m > 60 m`, dan `dist_water_m > 40 m` dikelompokkan dengan *connected components* 8-ketetanggaan. Jika ukuran klaster $\ge 3$ grid berdekatan $\rightarrow$ **Kelas 1 (Merah)**; jika $< 3$ grid $\rightarrow$ **Kelas 2 (Oranye)**.
     - **Kelas 3 — Rawan Sedang:** Sisa blok selain kriteria di atas.
- **Hasil Kuantitatif Aktual (11 Kelurahan):**

| Kelurahan | Atap (%) | Jalan (%) | Veg (%) | Air (%) | Bayangan (%) | Objek Atap | Grid 50m | Klaster Merah | Rawan Ekstrem (%) | Skor Rata² |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Angke** | 65,10 | 1,72 | 5,73 | 1,44 | 26,01 | 2.689 | 334 | 4 | 27,5 | 0,5914 |
| **Duri Selatan** | 67,80 | 2,64 | 4,09 | 0,70 | 24,77 | 2.829 | 225 | 4 | 23,6 | 0,5571 |
| **Duri Utara** | 69,38 | 2,04 | 3,16 | 0,68 | 24,73 | 2.945 | 220 | 5 | 27,3 | 0,5882 |
| **Jembatan Besi** | 64,12 | 1,86 | 5,97 | 2,47 | 25,58 | 3.002 | 234 | 3 | 26,5 | 0,5621 |
| **Jembatan Lima** | 69,21 | 1,67 | 4,02 | 0,13 | 24,97 | 2.526 | 190 | 4 | 26,8 | 0,6037 |
| **Kali Anyar** | 69,54 | 2,05 | 3,62 | 0,00 | 24,79 | 1.950 | 137 | 3 | **42,3** | **0,6311** |
| **Krendang** | 69,32 | 2,18 | 2,89 | 0,41 | 25,20 | 2.209 | 144 | 1 | **36,8** | **0,6139** |
| **Pekojan** | 64,67 | 2,32 | 7,22 | 0,15 | 25,65 | 2.412 | 323 | 4 | 22,3 | 0,5720 |
| **Roa Malaka** | 63,46 | 2,53 | 6,52 | 0,71 | 26,78 | 1.258 | 221 | 2 | **8,1** | **0,5334** |
| **Tambora** | 67,22 | 2,59 | 4,19 | 0,73 | 25,27 | 1.815 | 121 | 3 | 14,0 | 0,5678 |
| **Tanah Sereal** | 68,27 | 1,39 | 3,08 | 0,52 | 26,73 | 1.113 | 273 | 3 | **35,5** | 0,5992 |

---

### Proses 08 — Klasifikasi Bahan Atap & Objek Berbasis OBIA + Random Forest (`08_building_detection_and_identification.ipynb` + `08_sample_ground_truth.py`)
- **Input:** `{kel}_enhanced.jpg` (`05`), `{kel}_bilateral_smooth.png`, `_blackhat_valley.npy`, `_sato_tubeness.npy`, `_road_tubeness.npy` (`06`), `_mask.png` (`02`), `spatial_calibration.csv` (`03`), dan `ground_truth_samples.csv` (hasil anotasi GUI).
- **Output:** `results/08_ml_object_detection/ground_truth_samples.csv`, `ml_evaluation_report.txt`, `ml_confusion_matrix.png`, `Duri-Selatan_ml_material_map.png`, `ringkasan_bahan_atap_ml.csv` *(catatan: folder `results/08_building_detection/` berisi sisa keluaran versi Watershed klasik lama)*.
- **Tujuan:** Mengintegrasikan *Object-Based Image Analysis* (OBIA) dan *Machine Learning* untuk mengklasifikasikan **8 kelas objek**, khususnya **4 tipe material atap** guna pemetaan kerentanan fisik terhadap api (`Atap_Genteng`, `Atap_Seng_Cerah`, `Atap_Seng_Karat`, `Atap_Asbes_Beton`) serta objek pendukung (`Jalan`, `Pohon_Vegetasi`, `Air`, `Bayangan_Gang`).
- **Metode & Parameter Kunci:**
  1. **Pengambilan Ground Truth (`08_sample_ground_truth.py`):** Aplikasi GUI interaktif berbasis Tkinter + Pillow pada skala `0.5x`. Hingga audit ini, terkumpul **`1.201` titik sampel** pada kelurahan pilot **Duri Selatan** (rincian klik mentah: `Atap_Genteng` 288, `Jalan` 284, `Atap_Asbes_Beton` 174, `Bayangan_Gang` 120, `Atap_Seng_Cerah` 110, `Atap_Seng_Karat` 82, `Air` 72, `Pohon_Vegetasi` 71).
  2. **Segmentasi Superpixel SLIC:** `slic(rgb_smo, n_segments=n_seg, compactness=14.0, sigma=0.5, max_num_iter=5, enforce_connectivity=False)` dengan target luas ~25 $\text{m}^2$ per segmen (`n_seg` dibatasi `[1.200, 15.000]`).
  3. **Ekstraksi 21 Fitur per Superpixel (`build_superpixel_features`):**
     - **Fitur Warna Bersih (`06` — 9 fitur):** `L_mean`, `L_std`, `a_mean`, `b_mean`, `chroma_mean`, `H_mean`, `S_mean`, `V_mean`, `exg_mean`.
     - **Fitur Tekstur Permukaan (`05` — 2 fitur):** `tex_std_mean` (simpangan baku lokal $5\times 5$ pada citra *enhanced* pra-smoothing) dan `tex_lap_mean` (rata-rata $|\nabla^2 I|$ dengan `ksize=3`).
     - **Fitur Struktural & Konteks 15 m (`06` — 6 fitur):** `bh_mean`, `sato_mean`, `road_prob_mean`, `L_rel_15m` (beda kecerahan terhadap lingkungan 15 m), `chroma_rel_15m`, `road_dist_m` (jarak Euclidean ke koridor jalan `06`).
     - **Fitur Geometri (`regionprops_table` — 4 fitur):** `area_m2`, `solidity`, `eccentricity`, `aspect_ratio`.
  4. **Pelatihan Model `RandomForestClassifier`:**
     - Deduplikasi titik klik menjadi superpixel unik (`drop_duplicates(subset=["seg_id"], keep="last")`), split latih/uji **75% / 25%** (*stratified*), evaluasi **5-Fold Stratified Cross-Validation**, parameter model `n_estimators=200`, `max_depth=18`, `class_weight="balanced"`, `random_state=42`. Sebelum inferensi penuh, model dilatih ulang (*re-fit*) pada 100% segmen berlabel.
  5. **Post-Processing Topologi Objek Pasca-Prediksi:**
     - *Road Anchor:* Segmen dengan `road_prob_mean >= 0.40` (atau `>= 0.15` dengan probabilitas RF Jalan $\ge 0.25$) dikunci sebagai `Jalan`.
     - *Filter Komponen Air:* Hanya mempertahankan komponen `Air` kontinu $\ge 180\text{ m}^2$.
     - *Filter Komponen Jalan:* Hanya mempertahankan segmen koridor/lembah yang membentuk komponen memanjang (`axis_major_length >= 22.0 m` dan `aspect >= 2.2`) atau `road_prob_mean >= 0.25`. Segmen `Air`/`Jalan` yang gugur dialihkan ke kelas alternatif non-Jalan/non-Air dengan probabilitas tertinggi.
- **Hasil Kuantitatif Aktual (`ml_evaluation_report.txt` & `ringkasan_bahan_atap_ml.csv`):**
  - **5-Fold CV Accuracy:** **`74.59% (+/- 2.67%)`**; **Test Accuracy (25% split, 201 segmen uji):** **`74%`** (`macro avg` F1 = `0.63`, `weighted avg` F1 = `0.71`).

| Kelas Objek | Precision | Recall | F1-Score | Support (Test Split 25%) | Proporsi di Duri Selatan (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Atap_Genteng** | 0,70 | 0,90 | **0,79** | 31 | 10,40 |
| **Atap_Seng_Cerah** | 0,89 | 0,84 | **0,86** | 19 | 12,92 |
| **Atap_Seng_Karat** | **0,00** | **0,00** | **0,00** | 11 | 0,77 |
| **Atap_Asbes_Beton** | 0,73 | 0,75 | **0,74** | 36 | 42,82 |
| **Jalan** | 0,70 | 0,76 | **0,73** | 55 | 9,66 |
| **Pohon_Vegetasi** | 0,89 | 1,00 | **0,94** | 17 | 6,11 |
| **Air** | 0,50 | 0,18 | **0,27** | 11 | 0,60 |
| **Bayangan_Gang** | 0,70 | 0,76 | **0,73** | 21 | 16,73 |

---

## 3. Eksplorasi Indeks Spektral (NDVI, NDBI, NDWI/NDEI, LSWI, dll.) & Status Penerapannya

### A. Apa Itu Indeks Spektral Multispektral?
Dalam penginderaan jauh (*remote sensing*), **indeks spektral** adalah rumus kombinasi matematis antar-kanal panjang gelombang elektromagnetik (*spectral bands*) dari sensor satelit multispektral (seperti **Sentinel-2** atau **Landsat-8/9**) untuk menonjolkan fitur fisik tertentu secara kuantitatif:

| Indeks | Kepanjangan | Rumus Standar | Band Wajib | Objek Target & Relevansi Analisis Kebakaran |
| :--- | :--- | :--- | :--- | :--- |
| **NDVI** | *Normalized Difference Vegetation Index* | $\frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$ | Red, **NIR** | Mengukur kerapatan dan kehijauan vegetasi sehat (penyekat api alami). |
| **NDBI** | *Normalized Difference Built-up Index* | $\frac{\text{SWIR1} - \text{NIR}}{\text{SWIR1} + \text{NIR}}$ | **NIR**, **SWIR** | Memetakan area terbangun (*built-up area* / kepadatan bangunan perkotaan). |
| **NDWI** *(McFeeters)* | *Normalized Difference Water Index* *(kemungkinan dimaksud saat menulis "ndei")* | $\frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$ | Green, **NIR** | Mendeteksi permukaan badan air terbuka (sumber air pemadam/kanal) atau indeks kelembapan kanopi (*Gao*, NIR–SWIR). |
| **MNDWI** | *Modified Normalized Difference Water Index* | $\frac{\text{Green} - \text{SWIR1}}{\text{Green} + \text{SWIR1}}$ | Green, **SWIR** | Varian NDWI yang lebih akurat memisahkan air sungai/kanal dari bayangan gedung di kawasan urban padat. |
| **LSWI** | *Land Surface Water Index* | $\frac{\text{NIR} - \text{SWIR1}}{\text{NIR} + \text{SWIR1}}$ | **NIR**, **SWIR** | Mengukur kandungan air permukaan tanah dan vegetasi (indikator kekeringan/tingkat kekeringan bahan bakar). |
| **NBR** | *Normalized Burn Ratio* | $\frac{\text{NIR} - \text{SWIR2}}{\text{NIR} + \text{SWIR2}}$ | **NIR**, **SWIR2** | Memetakan tingkat kerentanan/keparahan area bekas terbakar (*burn severity*). |

> **Catatan Istilah "NDEI":** Dalam literatur penginderaan jauh standar, singkatan yang lazim digunakan adalah **NDWI** (*Water Index*) atau **NDBI** (*Built-up Index*), atau varian **NDMI** (*Moisture Index*). Kemungkinan besar "ndei" merupakan salah ketik dari **NDWI**.

### B. Apakah Sudah Diterapkan di Proyek Ini?

> **Status: BELUM diterapkan, dan TIDAK BISA langsung diterapkan pada dataset saat ini.**
> - **Penyebab Teknis:** Seluruh citra mentah di `dataset/raw/` adalah **citra RGB 3-kanal (`.jpg`) hasil ekspor Google Earth** yang hanya menyimpan spektrum tampak (**Red, Green, Blue**). Data tersebut **tidak memiliki kanal inframerah dekat (NIR)** maupun **inframerah gelombang pendek (SWIR)** yang menjadi komponen wajib rumus NDVI, NDBI, NDWI, maupun LSWI.
> - **Substitusi Berbasis RGB yang Sudah Diterapkan:** Untuk memisahkan vegetasi dan material pada citra RGB tanpa band NIR/SWIR, proyek ini telah menerapkan:
>   1. **ExG (*Excess Green Index*)** $= 2G - R - B$ (pada Tahap `06`, `07`, dan `08`) sebagai pengganti NDVI untuk mendeteksi vegetasi.
>   2. **Transformasi Ruang Warna Perseptual (CIELAB & HSV)** termasuk `Chroma`, `L*`, `a*`, `b*`, serta **kontras lokal 15 m** (`L_rel_15m`, `chroma_rel_15m`) pada Tahap `08`.

### C. Opsi Pengembangan Jika Ingin Menambah Indeks Spektral
1. **Tetap di Citra Google Earth (Tanpa Ganti Dataset) — Indeks Spektral RGB:** Tambahkan indeks berbasis kanal tampak langsung ke daftar fitur Tahap `08`, antara lain:
   - **VARI** (*Visible Atmospherically Resistant Index*): $\frac{G - R}{G + R - B}$
   - **NGRDI** (*Normalized Green-Red Difference Index*): $\frac{G - R}{G + R + \epsilon}$
   - **Redness / Rust Index** (khusus membantu memisahkan `Atap_Genteng` vs `Atap_Seng_Karat` vs `Atap_Asbes_Beton`): $\frac{R - B}{R + B + \epsilon}$ dan $\frac{R - G}{R + G + \epsilon}$.
2. **Fusi Multi-Sensor (Opsional Skala Grid):** Jika membutuhkan **NDVI, NDBI, NDWI, dan LSWI asli**, unduh citra **Sentinel-2 L2A** (resolusi spasial 10–20 m/piksel) untuk wilayah Tambora dan agregasikan nilainya ke setiap sel grid **$50\text{ m} \times 50\text{ m}$** dari Tahap `04` sebagai fitur tambahan tingkat blok. (Catatan: Sentinel-2 tidak cukup tajam untuk membedakan atap rumah individual seluas 20–50 $\text{m}^2$, sehingga Google Earth tetap wajib dipertahankan untuk segmentasi objek.)

---

## 4. Audit Metodologi: Apakah Proses `01`–`08` Sudah Tepat & Dibutuhkan?

### A. Matriks Evaluasi Kelayakan Tiap Tahap

| Tahap | Apakah Tepat? | Apakah Dibutuhkan? | Evaluasi & Catatan Audit |
| :--- | :--- | :--- | :--- |
| **01 (IQA)** | **Tepat** | **Dibutuhkan** | Memberi dasar kuantitatif objektif ($\mu, \sigma, P_1$–$P_{99}, H$) sebelum melakukan *enhancement*. |
| **02 (ROI Masking)** | **Tepat** | **Sangat Dibutuhkan** | Menghilangkan 33%–85% piksel luar batas kelurahan agar statistik kepadatan tidak bias. |
| **03 (Kalibrasi GSD)** | **Tepat** | **Sangat Dibutuhkan** | Mengoreksi perbedaan level zoom Google Earth antar-kelurahan (13,44 vs 30,26 cm/px). |
| **04 (Grid 50m)** | **Tepat** | **Dibutuhkan** | Unit analisis taktis $50\text{ m} \times 50\text{ m}$ (2.422 sel) menjadi fondasi peta zonasi Tahap `07`. |
| **05 (Enhancement)** | **Tepat** | **Dibutuhkan** | CLAHE LAB menjaga warna dan mengangkat bayangan gang; artefak `enhanced.jpg` dipakai langsung oleh `06` dan sebagai **fitur tekstur** di `08`. |
| **06 (Fitur Struktural)** | **Tepat** *(catatan dokumentasi)* | **Dibutuhkan** | Ke-4 keluarannya (`bilateral_smooth`, `blackhat_valley`, `road_tubeness`, `sato_tubeness`) kini **semuanya terpakai** oleh `07` dan `08`. *(Catatan: nama variabel/markdown di `06`/`07` masih menyebut `road_tubeness` sebagai "Sato Road Tubeness", padahal metode utamanya adalah 12-Direction Line Opening + Collinear Linking dan fitur Sato disimpan terpisah di `sato_tubeness.npy`.)* |
| **07 (Klasifikasi & Zonasi)** | **Tepat, tapi tumpang tindih dengan 08** | **Dibutuhkan** | Satu-satunya tahap yang menghasilkan peta zonasi kerawanan 11 kelurahan. Namun klasifikasi 5 kelasnya masih berbasis aturan manual, dan terdapat beberapa konstanta `PARAMS` sisa kode lama (`ROAD_SATO_PCT`, `ROAD_MIN_LEN_M`, `ROAD_MIN_AREA_M2`) yang tidak lagi dipakai di fungsi. |
| **08 (OBIA + Random Forest)** | **Arah Tepat, Belum Selesai** | **Dibutuhkan, perlu integrasi** | Konsep OBIA + Random Forest untuk memetakan material atap sudah tepat secara metodologi, **namun terdapat 5 temuan teknis penting** yang perlu segera diperbaiki sebelum dipakai ke seluruh 11 kelurahan. |

---

### B. 5 Temuan Kritis pada Proses `08` & Rekomendasi Perbaikan

1. **Performa Gagal pada Kelas Kritis `Atap_Seng_Karat` (`F1 = 0.00`) dan `Air` (`F1 = 0.27`)**
   - Berdasarkan `results/08_ml_object_detection/ml_evaluation_report.txt`, meskipun akurasi 5-Fold CV mencapai `74.59%`, Random Forest mencatat **Precision = `0.00`, Recall = `0.00`, F1 = `0.00`** untuk **`Atap_Seng_Karat`** (11 segmen uji), padahal kelas ini disebut sebagai **material paling rentan terbakar**. Kelas **`Air`** juga sangat rendah (`F1 = 0.27`, recall `0.18`).
   - *Rekomendasi:* Periksa matriks kebingungan (*confusion matrix*) untuk melihat ke kelas mana `Atap_Seng_Karat` tertukar (kemungkinan besar ke `Atap_Genteng` atau `Atap_Asbes_Beton`), perbanyak sampel unik yang tersebar (bukan klik berdekatan pada satu atap), serta tambahkan fitur **indeks kemerahan/karat RGB** dan **fitur tekstur GLCM** (homogenitas/energi/entropi lokal).

2. **Bug Distorsi Rata-Rata Linear pada Kanal Hue HSV (`H_mean`)**
   - Pada `build_superpixel_features`, nilai Hue dirata-ratakan secara linear (`seg_mean(hsv[..., 0])`). Padahal kanal Hue bersifat melingkar (*circular*: nilai `0` dan `180` di OpenCV sama-sama merah). Merata-ratakan piksel atap merah/oranye/cokelat karat di sekitar batas `0`/`180` menghasilkan nilai tengah buatan (area cyan/hijau ~90).
   - *Rekomendasi:* Ubah fitur `H_mean` menjadi representasi trigonometri melingkar **`H_sin = sin(2πH/180)`** dan **`H_cos = cos(2πH/180)`** sebelum dirata-ratakan per superpixel.

3. **Bug Deduplikasi Sampel & Potensi Tabrakan ID Antar-Kelurahan**
   - Dari **1.201 titik klik** di `ground_truth_samples.csv`, banyak titik jatuh di superpixel yang sama (di `08_building_detection_and_identification.ipynb`, baris duplikat langsung dibuang dengan `drop_duplicates(subset=["seg_id"], keep="last")`, menyisakan test split 201 segmen pada rasio 25%).
   - Jika suatu saat sampel ground truth ditambahkan dari **kelurahan ke-2 dan seterusnya**, penomoran `seg_id` SLIC selalu dimulai dari `1` di tiap kelurahan sehingga `subset=["seg_id"]` akan **menghapus sampel valid dari kelurahan lain**.
   - *Rekomendasi:* Ganti kunci deduplikasi menjadi **`subset=["kelurahan", "seg_id"]`**, gunakan *majority voting* label bila 1 superpixel diklik >1 kali dengan label berbeda, dan pertimbangkan pengambilan sampel berbasis blok/wilayah terpisah (*Spatial Group K-Fold*) agar skor validasi tidak optimistis akibat segmen bertetangga yang hampir identik.

4. **Proses `07` dan `08` Masih Berdiri Terpisah & `08` Baru Mencakup 1 Kelurahan**
   - Saat ini `07` (zonasi risiko 11 kelurahan tanpa membedakan material atap) dan `08` (klasifikasi 4 bahan atap baru di **Duri Selatan**) berjalan paralel tanpa sambungan output. Keduanya juga melakukan pekerjaan berulang pada klasifikasi `Jalan`, `Vegetasi`, `Air`, dan `Bayangan`.
   - Selain itu, melatih model hanya pada 1 kelurahan (**Duri Selatan**, `GSD = 13.45 cm/px`) lalu langsung menerapkannya ke kelurahan dengan resolusi jauh lebih kasar (**Tanah Sereal**, `GSD = 30.26 cm/px` atau **Roa Malaka**, `21.67 cm/px`) berisiko mengalami pergeseran distribusi (*domain shift*) pada fitur tekstur (`tex_lap_mean`, `tex_std_mean`) dan luas segmen.
   - *Rekomendasi:* Ambil sampel *ground truth* tambahan secara proporsional dari 2–3 kelurahan dengan GSD berbeda (misal Tambora/Duri Selatan + Pekojan/Tanah Sereal), lalu **agregasikan output probabilitas/proporsi bahan atap dari Tahap `08` ke dalam tabel grid $50\text{ m} \times 50\text{ m}$ Tahap `04`/`07`** sebagai bobot kerentanan material pada peta zonasi kebakaran final.

5. **Kebersihan Repositori & Sinkronisasi Dokumentasi Notebook**
   - Nama file notebook masih `08_building_detection_and_identification.ipynb` (judul lama saat masih Watershed deteksi bangunan individual) dan folder output lama `results/08_building_detection/` masih tersisa.
   - Markdown Cell 1 di notebook `08` menyebut vektor fitur berdimensi **$\mathbb{R}^{18}$**, padahal kode sebenarnya mengekstrak **21 fitur** (`FEATURE_COLS`).
   - Direktori `__pycache__/08_sample_ground_truth.cpython-313.pyc` ikut ter-commit pada `6e8bbaa` — sebaiknya dihapus dari tracking Git dan dimasukkan ke `.gitignore`.
