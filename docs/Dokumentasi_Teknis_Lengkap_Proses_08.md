# Dokumentasi Teknis Lengkap Proses 08: Klasifikasi Material Atap & Objek Lingkungan (`OBIA + Random Forest`)

**Notebook Utama:** `08_building_detection_and_identification.ipynb`  
**Skrip Pendukung:** `08_sample_ground_truth.py`, `experiments/gt_pick_gcp.py`, `experiments/gt_enrich_osm_openbuildings.py`  
**Cakupan:** Seluruh **11 Kelurahan** Kecamatan Tambora, Jakarta Barat (`2.422` petak grid mikro $50\text{ m} \times 50\text{ m}$)  

Dokumen ini membedah secara teknis alur kerja **Proses 08 dari awal hingga akhir** — mulai dari evolusi desain, arsitektur input dari tahap sebelumnya, pembuatan & pengayaan *ground truth* lintas resolusi, segmentasi *edge-aware*, ekstraksi **47 fitur** secara vektoris, pelatihan **Random Forest** berbobot & validasi silang bebas kebocoran, *post-processing* topologi objek, hingga ekspor agregasi grid $50\text{ m} \times 50\text{ m}$ sebagai masukan Tahap `09`.

---

## 1. Tujuan & Evolusi Teknis Proses 08

Dalam pemodelan kerawanan kebakaran permukiman padat Tambora, informasi *"ada atau tidaknya bangunan"* (Tahap `07`) belum cukup untuk memprediksi kecepatan rambat api di dalam satu blok. Oleh karena itu, Proses `08` bertugas memecah tutupan lahan menjadi **8 kelas detail** — terdiri atas **4 material atap** dan **4 objek lingkungan pendukung**:

| `class_id` | Nama Kelas | Warna Overlay (RGB) | Peran dalam Analisis Kebakaran |
| :---: | :--- | :--- | :--- |
| `1` | `Atap_Genteng` | `(230, 110, 40)` Oranye | Tanah liat/terakota; relatif lebih tahan percikan dibanding seng tipis. |
| `2` | `Atap_Seng_Cerah` | `(245, 245, 245)` Putih | Seng baru/spandek reflektif; konduktor panas tinggi saat kebakaran tetangga. |
| `3` | `Atap_Seng_Karat` | `(150, 80, 30)` Cokelat tua | Seng tua/lapuk/terkorosi; umumnya menandakan bangunan semi-permanen paling rentan. |
| `4` | `Atap_Asbes_Beton` | `(165, 165, 165)` Abu-abu | Atap asbes/dak beton abu-abu (dominan di permukiman padat Tambora). |
| `5` | `Jalan` | `(0, 130, 255)` Biru terang | Akses armada Damkar & koridor *firebreak* pemutus rambat api. |
| `6` | `Pohon_Vegetasi` | `(40, 190, 40)` Hijau | Penyekat vegetasi alami / ruang terbuka hijau. |
| `7` | `Air` | `(0, 210, 220)` Cyan | Sumber air pemadaman (kali/kanal) & pembatas alami. |
| `8` | `Bayangan_Gang` | `(60, 40, 80)` Ungu gelap | Celah gang sempit $1\text{–}2\text{ m}$ & bayangan antar-atap (penghambat evakuasi). |

### Jejak Evolusi Metode & Kenaikan Performa

Proses `08` mengalami 5 tahap penyempurnaan berbasis eksperimen terukur:

| Versi / Tahap | Segmentasi Objek | Jumlah Fitur | Data Latih | 5-Fold CV Acc | Macro F1 | `Atap_Seng_Karat` F1 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **Baseline Awal (SLIC 21 Fitur)** | SLIC | 21 | Duri Selatan (`1.201` klik, `drop_duplicates`) | `74,59%` | `0,63` | `0,00` |
| **SLIC 38 Fitur + Majority Vote** | SLIC | 38 | Duri Selatan (`810` segmen unik) | `75,68%` | `0,71` | `0,13` |
| **`Exp 1` (Baseline Ulang GT Baru)** | SLIC | 38 | Duri Selatan (`760–772` segmen unik) | `73,97%` | `69,65%` | `0,17` |
| **`Exp 3C` (Felzenszwalb + 47 Fitur)** | **MBI-Guided Felzenszwalb** | **47** | Duri Selatan (`760` segmen unik) | `79,87%` | `74,60%` | `0,29` |
| **Final Proses `08` (Hybrid `3B+3C`, 11 Kel.)** | **MBI-Guided Felzenszwalb** | **47** | **`760` manual (`w=1,0`) + `907` weak OSM (`w=0,4`) lintas 3 GSD** | **`80,39%`** | **`76,23%`** | **`0,39`** |

---

## 2. Arsitektur Data Input & Skala Kerja (`SCALE = 0.5`)

Proses `08` tidak bekerja dari citra mentah `dataset/raw/`, melainkan menggabungkan keluaran terkalibrasi dari lima tahap sebelumnya pada **skala kerja `0.5x`** (`4096 × 2686 px` per kelurahan, agar efisien memori & selaras dengan resolusi output Tahap `06`):

| Tahap Asal | File yang Dibaca | Peran Teknis di Proses `08` |
| :--- | :--- | :--- |
| **Tahap `02`** (`results/02_ROI/`) | `{kel}_ROI.jpg`, `{kel}_mask.png` | Warna alami pra-CLAHE (menjaga kecerahan/saturasi asli atap sebelum ekualisasi lokal) & masker poligon batas kelurahan (`roi_s`). |
| **Tahap `03`** (`results/03_spatial_preparation/`) | `spatial_calibration.csv` | Kalibrasi `gsd_meter_per_pixel` per kelurahan ($13,44\text{–}30,26\text{ cm/px}$) untuk menghitung `gsd_s = gsd_m / 0.5` sehingga ukuran kernel, filter luas (`180 m²`), dan jarak (`15 m`, `20 m`, `12 m`) bersifat **invarian terhadap skala zoom**. |
| **Tahap `04`** (`results/04_grid_partitioning/`) | `grid_index.csv` | Koordinat `2.422` petak grid mikro $50\text{ m} \times 50\text{ m}$ untuk agregasi proporsi material atap di akhir proses. |
| **Tahap `05`** (`results/05_enhanced/`) | `{kel}_enhanced.jpg` | Citra hasil CLAHE + Bilateral + Unsharp Mask untuk mengekstrak tekstur lokal (Std, Laplacian, Sobel) dan **GLCM** di area atap maupun gang gelap. |
| **Tahap `06`** (`results/06_structural_features/`) | `_bilateral_smooth.png`, `_blackhat_valley.npy`, `_sato_tubeness.npy`, `_road_tubeness.npy` | Citra halus bebas derau untuk segmentasi & warna bersih, serta fitur struktural lembah gang dan jangkar koridor jalan utama. |

---

## 3. Tahap Awal: Pengumpulan & Pengayaan Ground Truth (Manual + OSM)

### A. Pengambilan Ground Truth Manual (`08_sample_ground_truth.py`)
1. Melalui aplikasi GUI Tkinter + Pillow pada skala `0.5x`, pengguna menandai titik piksel `(x_s, y_s)` di dalam `roi_s` kelurahan **Duri Selatan** (`GSD = 13,45 cm/px`).
2. Total terkumpul **`1.163` titik sampel** ke `results/08_ml_object_detection/ground_truth_samples.csv`:
   `Jalan` (`284`), `Atap_Genteng` (`278`), `Atap_Asbes_Beton` (`160`), `Bayangan_Gang` (`116`), `Atap_Seng_Cerah` (`103`), `Atap_Seng_Karat` (`79`), `Air` (`72`), `Pohon_Vegetasi` (`71`).

### B. Pengayaan Weak Label OSM Lintas GSD (`gt_pick_gcp.py` + `gt_enrich_osm_openbuildings.py`)
Karena model yang hanya dilatih pada `Duri Selatan` (`13,45 cm/px`) rentan mengalami *domain shift* saat memprediksi kelurahan beresolusi lebih kasar seperti `Tanah Sereal` (`30,26 cm/px`), dilakukan pengayaan *weak ground truth* pada **3 kelurahan perwakilan spektrum GSD**:

1. **Georeferencing Homografi (`gt_pick_gcp.py`):**
   - Menandai titik ikat persimpangan jalan `(x_s, y_s)` terhadap koordinat WGS84 `(lat, lon)` Google Maps/Earth (`cv2.findHomography`), lalu memproyeksikan poligon OpenStreetMap (OSM) dari Overpass API ke koordinat citra `0.5x`.
   - Hasil validasi GCP: **`Pekojan`** (`20,95 cm/px`, GCP terkalibrasi) dan **`Tanah Sereal`** (`30,26 cm/px`, `8` GCP, `RMSE = 1,84 px`), ditambah **`Duri Selatan`** (`13,45 cm/px`).
2. **Erosi Masker & Penyaringan *Teacher-RF* (Mitigasi *Label Noise*):**
   - Poligon OSM dierosi (`kernel 5×5` untuk bangunan/air, `3×3` untuk jalan/vegetasi) untuk membuang ketidaktepatan tepi poligon.
   - Segmen yang tertutup masker tererosi $\ge 80\%$ disaring menggunakan *Teacher Random Forest* (dilatih dari GT manual): label lemah **hanya diterima** apabila *Teacher* sepakat dengan kategori OSM dan memiliki probabilitas `>= 0,70` (khusus poligon `building`, *Teacher* memecahnya menjadi salah satu dari 4 kelas material atap `1..4`, maksimal `100` segmen per kelas).
3. **Pemetaan ke Segmen & Penghindaran Tumpang Tindih di Proses `08`:**
   - Pada `08_building_detection_and_identification.ipynb`, GT manual (`ground_truth_samples.csv`) dan *weak GT* OSM (`results/experiments/enriched_gt/enriched_ground_truth_samples.csv`) dipetakan ke ID segmen hasil Felzenszwalb menggunakan **majority voting per `["kelurahan", "seg_id"]`**.
   - Semua segmen *weak* yang kebetulan bertumpuk dengan segmen manual otomatis dibuang agar **GT manual tetap murni (`sample_weight = 1,0`)**.
   - Hasil akhir data latih: **`760` segmen unik manual** (`0` konflik label) + **`907` segmen unik *weak* OSM** (`Duri Selatan`: `231` segmen dari `242` kandidat yang bebas overlap manual, `Pekojan`: `319`, `Tanah Sereal`: `357`; masing-masing berbobot **`sample_weight = 0,4`**).

---

## 4. Segmentasi Objek *Edge-Aware*: MBI-Guided Felzenszwalb

Pada versi awal (`SLIC`), superpixel berbentuk petak relatif seragam sehingga sering memotong melintasi tepi atap dan mencampur piksel atap dengan bayangan gang dalam satu objek. Mulai versi final (`Exp 3C`), Proses `08` menggunakan **MBI-Guided Felzenszwalb Segmentation**:

1. **Menghitung Peta Kontras Bangunan (*Morphological Building Index* / MBI):**
   - Diambil citra kecerahan $B = \max(R, G, B)$ dari `{kel}_bilateral_smooth.png`.
   - Diterapkan operasi *white top-hat* linear pada **4 skala panjang fisik** ($s \in \{3, 6, 10, 14\}\text{ m}$, dikonversi ke panjang kernel ganjil $L_s = \max(3, \text{round}(s / \text{gsd}_s) \mid 1)$) dan **4 arah** ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$):
     $$\text{WTH}(s, \theta) = B - \gamma_{L_s, \theta}(B)$$
   - Peta **MBI** adalah rata-rata profil diferensial (*Differential Morphological Profile* / DMP) antarskala berturutan:
     $$\text{MBI} = \frac{1}{12} \sum_{\theta} \sum_{k=1}^{3} \big|\text{WTH}(s_{k+1}, \theta) - \text{WTH}(s_k, \theta)\big|$$
   - Peta **MSI** (*Morphological Shadow Index*) dihitung secara simetris memakai *black top-hat* $\text{BTH}(s, \theta) = \phi_{L_s, \theta}(B) - B$.
2. **Pembentukan Citra Pemandu 4-Kanal & Segmentasi Graf:**
   - Peta MBI dinormalisasi oleh persentil ke-98 di dalam ROI ($\text{MBI}_{\text{norm}} = \text{clip}(\text{MBI} / P_{98}(\text{MBI}), 0, 1)$), lalu digabung dengan RGB halus:
     $$I_{\text{guided}} = \big[R/255,\ G/255,\ B/255,\ 0{,}45 \cdot \text{MBI}_{\text{norm}}\big]$$
   - Dijalankan algoritma graf **Felzenszwalb & Huttenlocher (`skimage.segmentation.felzenszwalb`)** dengan `scale = 45.0`, `sigma = 0.8`, dan ukuran segmen minimal adaptif terhadap GSD setara luas atap kecil $\approx 6\text{ m}^2$:
     $$\text{min\_size\_px} = \text{clip}\!\left(\text{round}\!\left(\frac{6{,}0}{\text{gsd}_s^2}\right),\ 35,\ 80\right)$$
   - Piksel di luar `roi_s` diset ke `0`. Di Duri Selatan, langkah ini menghasilkan `20.340` objek yang batasnya menempel rapi pada pinggiran atap dan koridor gang (membuktikan kenaikan akurasi 8-kelas dari `73,97%` → `79,87%` sebelum penambahan data OSM).

---

## 5. Ekstraksi 47 Fitur per Segmen (`build_superpixel_features`)

Agar komputasi pada puluhan ribu segmen tetap cepat (< 2 detik setelah segmentasi), agregasi rata-rata (`seg_mean`) dan simpangan baku (`seg_std`) dihitung secara **vektoris penuh** memakai `np.bincount(flat_seg, weights=arr.ravel())` tanpa *loop* per segmen. Total **47 fitur** terbagi ke dalam 8 kelompok:

### Kelompok 1 — Warna Bersih Pasca-Bilateral (`06` `_bilateral_smooth.png`, 12 fitur)
- Ruang **CIELAB**: `L_mean`, `L_std`, `a_mean`, `a_std`, `b_mean`, `b_std`, serta kroma perseptual `chroma_mean` ($C^* = \sqrt{(a^*-128)^2 + (b^*-128)^2}$).
- Ruang **HSV dengan Hue Melingkar**: pada OpenCV, sudut Hue merah berada di sekitar $0^\circ$ dan $180^\circ$ sehingga rata-rata linear merusak warna merah–cokelat (genteng & seng karat). Oleh sebab itu dipakai proyeksi trigonometri:
  $$H_{\sin} = \sin\!\left(\frac{2\pi H}{180}\right), \qquad H_{\cos} = \cos\!\left(\frac{2\pi H}{180}\right)$$
  menghasilkan `H_sin_mean`, `H_cos_mean`, ditambah `S_mean`, `S_std`, dan `V_mean`.

### Kelompok 2 — Warna Alami Pra-CLAHE (`02` `_ROI.jpg`, 7 fitur)
- `L_raw_mean`, `L_raw_std`, `a_raw_mean`, `b_raw_mean`, `chroma_raw_mean`, `S_raw_mean`, `V_raw_mean`.
- Penting untuk mempertahankan perbedaan kecerahan dan saturasi absolut antar-atap (misal memisahkan `Atap_Seng_Cerah` vs `Atap_Asbes_Beton` atau `Air` gelap vs `Jalan` aspal) yang sebagian terkompresi oleh normalisasi lokal CLAHE di Tahap `05`.

### Kelompok 3 — Indeks Spektral Berbasis RGB (6 fitur)
Karena dataset Google Earth hanya memiliki 3 band tampak ($R, G, B \in [0,1]$) tanpa NIR/SWIR, digunakan 6 indeks RGB dengan $\epsilon = 10^{-5}$:
- `exg_mean`: $\text{ExG} = 2G - R - B$ (pemisah vegetasi kuat).
- `vari_mean`: $\text{VARI} = \text{clip}\!\left(\frac{G - R}{G + R - B + \epsilon}, -3, 3\right)$ (indeks vegetasi tahan atmosfer).
- `ngrdi_mean`: $\text{NGRDI} = \frac{G - R}{G + R + \epsilon}$.
- `gli_mean`: $\text{GLI} = \frac{2G - R - B}{2G + R + B + \epsilon}$.
- `red_rb_mean`: $\frac{R - B}{R + B + \epsilon}$ & `red_rg_mean`: $\frac{R - G}{R + G + \epsilon}$ (menonjolkan rona kemerahan/kecokelatan pada `Atap_Genteng` dan `Atap_Seng_Karat`).

### Kelompok 4 — Tekstur Permukaan Mikro (`05` `_enhanced.jpg`, 3 fitur)
Dihitung pada citra grayscale Tahap `05` sebelum *bilateral smoothing* Tahap `06`:
- `tex_std_mean`: simpangan baku lokal pada jendela $5\times 5$.
- `tex_lap_mean`: $|\nabla^2 I|$ via `cv2.Laplacian(..., ksize=3)`.
- `tex_grad_mean`: magnitudo gradien Sobel $\sqrt{G_x^2 + G_y^2}$ (seng bergelombang dan tajuk pohon memiliki energi gradien tinggi dibanding air/aspal halus).

### Kelompok 5 — Fitur Struktural & Konteks Lingkungan 15 m (`06`, 6 fitur)
- `bh_mean`: rata-rata peta lembah *Black-Hat*.
- `sato_mean`: rata-rata *Sato ridge/tubeness*.
- `road_prob_mean`: rata-rata probabilitas koridor jalan kontinu (`_road_tubeness.npy`).
- `L_rel_15m` & `chroma_rel_15m`: selisih $L^*$ dan $C^*$ terhadap rata-rata lingkungan radius $\approx 15\text{ m}$ (`k_ctx = max(15, round(15/gsd_s)|1)`) untuk membedakan atap yang menonjol terang terhadap sekitarnya vs gang cekung gelap.
- `road_dist_m`: jarak Euclidean (meter) ke piksel jaringan jalan utama (`road_map > 0.5`) via `distance_transform_edt`.

### Kelompok 6 — Geometri Segmen (`regionprops_table`, 4 fitur)
- `area_m2`: luas fisik segmen dalam $\text{m}^2$ ($\text{jumlah\_piksel} \times \text{gsd}_s^2$).
- `solidity`: rasio luas objek terhadap *convex hull*-nya.
- `eccentricity`: kelonjongan elips ekuivalen ($0$ = bulat, $\to 1$ = memanjang seperti jalan/kali).
- `aspect_ratio`: $\text{axis\_major\_length} / \max(\text{axis\_minor\_length}, 1)$.

### Kelompok 7 — Indeks Morfologi Bangunan & Bayangan (`MBI/MSI`, 4 fitur)
- `mbi_mean`, `mbi_std` (kekuatan respons struktur bangunan terang di sekitar batas persegi).
- `msi_mean`, `msi_std` (kekuatan respons bayangan/lembah struktural yang mendampingi bangunan).

### Kelompok 8 — Tekstur GLCM per Segmen (`compute_fast_glcm_per_segment`, 5 fitur)
Mengadaptasi *Kuffer et al. (2016)*, tekstur dihitung khusus pada **pasangan piksel yang berada di dalam segmen yang sama** (agar tepi antar-objek tidak mencemari statistik tekstur):
- Grayscale Tahap `05` dikuantisasi ke $N_g = 16$ tingkat ($0\dots 15$).
- Untuk 4 pergeseran arah simetris $\{(0,1), (1,0), (1,1), (1,-1)\}$, pasangan $(q_1, q_2)$ dengan `seg_id_1 == seg_id_2 > 0` diakumulasikan secara vektoris ke matriks ko-okurensi ternormalisasi $P(i,j)$ lewat `np.bincount`, lalu dihitung 5 deskriptor Haralick:
  1. `glcm_contrast`: $\sum_{i,j} P(i,j)\,(i - j)^2$
  2. `glcm_dissimilarity`: $\sum_{i,j} P(i,j)\,|i - j|$
  3. `glcm_homogeneity`: $\sum_{i,j} \frac{P(i,j)}{1 + (i - j)^2}$
  4. `glcm_energy`: $\sqrt{\sum_{i,j} P(i,j)^2}$
  5. `glcm_entropy`: $-\sum_{i,j:\,P>0} P(i,j)\log_2 P(i,j)$

Nilai `inf` / `-inf` diganti `NaN` lalu `.fillna(0.0)` sehingga matriks fitur $100\%$ bersih sebelum masuk ke model.

---

## 6. Pelatihan Random Forest Berbobot & Validasi Silang Bebas Kebocoran

1. **Konfigurasi Model:**
   ```python
   RandomForestClassifier(
       n_estimators=300,
       max_depth=18,
       class_weight="balanced",
       random_state=42,
       n_jobs=-1,
   )
   ```
   Prediksi kelas menggunakan suara terbanyak $T = 300$ pohon keputusan, sedangkan `class_weight="balanced"` menjaga agar kelas minoritas seperti `Atap_Seng_Karat` (`50` segmen) dan `Air` (`32` segmen) tetap mendapat bobot penalti seimbang.

2. **Protokol Evaluasi *Leakage-Free* (`StratifiedKFold(n_splits=5)`):**
   - Pengukuran performa **hanya dilakukan terhadap 760 segmen GT manual** agar angka akurasi mencerminkan kebenaran manusia tanpa bias label lemah.
   - Di dalam tiap *fold* `(tr_idx, va_idx)`:
     - Data latih fold = `GT Manual[tr_idx]` (`sample_weight = 1,0`) + `907 Weak OSM` (`sample_weight = 0,4`).
     - Data uji = `GT Manual[va_idx]` murni (tidak pernah menyentuh proses *weak-labeling* maupun *fit* fold tersebut).
   - Setelah laporan evaluasi dan *confusion matrix* (`ml_evaluation_report.txt` & `ml_confusion_matrix.png`) disimpan, model final dilatih ulang pada seluruh **`760` segmen manual + `907` segmen *weak* OSM** dengan bobot yang sama.

3. **Hasil Evaluasi Terverifikasi (`ml_evaluation_report.txt`):**
   - **5-Fold CV Accuracy:** **`80,39% (+/- 2,74%)`**
   - **5-Fold Macro F1:** **`76,23% (+/- 5,00%)`**
   - **Evaluasi OOF Keseluruhan (`760` segmen):** Accuracy = **`0,80`**, `macro avg` F1 = **`0,76`**, `weighted avg` F1 = **`0,80`**.

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Atap_Genteng` | 0,76 | 0,91 | **0,82** | 137 |
| `Atap_Seng_Cerah` | 0,85 | 0,89 | **0,87** | 72 |
| `Atap_Seng_Karat` | **0,58** | **0,30** | **0,39** | 50 |
| `Atap_Asbes_Beton` | 0,80 | 0,78 | **0,79** | 137 |
| `Jalan` | 0,84 | 0,84 | **0,84** | 198 |
| `Pohon_Vegetasi` | 0,87 | 0,90 | **0,88** | 68 |
| `Air` | 0,77 | 0,62 | **0,69** | 32 |
| `Bayangan_Gang` | 0,78 | 0,82 | **0,80** | 66 |

---

## 7. Inferensi Penuh & *Post-Processing* Topologi Objek

Setelah `clf.predict_proba(...)` memprediksi probabilitas 8 kelas untuk setiap segmen di sebuah kelurahan, dilakukan **3 langkah penyempurnaan topologi** agar objek geografis kontinu tidak terpecah atau tertukar dengan atap abu-abu:

1. **Jangkar Koridor Jalan Utama (`strong_road_anchor`):**
   - Segmen dengan `road_prob_mean >= 0.40` (atau `road_prob_mean >= 0.15` sekaligus probabilitas RF untuk `Jalan` $\ge 0,25$) langsung dikunci sebagai kelas **`Jalan` (`5`)** agar badan aspal utama dari Tahap `06` tidak tertimpa kelas `Atap_Asbes_Beton`.
2. **Filter Komponen Kontinu `Air` (`7`):**
   - Seluruh piksel yang terprediksi `Air` digabungkan dengan *connected components* (`skimage.measure.label`). Hanya komponen dengan luas fisik $\ge 180\text{ m}^2$ yang dipertahankan sebagai `Air` (mencegah genangan kecil atau bayangan atap gelap dikira sungai).
3. **Filter Koridor & Elongasi `Jalan` (`5`):**
   - Kandidat jalan di luar jangkar `road_prob_mean >= 0.25` harus memenuhi konteks koridor (`road_prob_mean >= 0.10` atau `road_dist_m <= 20.0 m` atau `bh_mean >= 8.0 & L_rel_15m <= 0.0`).
   - Untuk menyambungkan celah kecil akibat bayangan/kendaraan sebelum evaluasi panjang, masker kandidat jalan ditutup ringan via `cv2.MORPH_CLOSE` elips **`5×5`**, lalu diukur komponen terhubungnya dengan syarat panjang sumbu utama **`>= 12,0 m`** dan rasio aspek **`>= 1,6`** (tetapi hanya segmen RF asli di `road_mask` yang dipertahankan, bukan piksel penutup celah).
4. **Pengalihan Probabilistik (*Fallback*):**
   - Segmen `Air` atau `Jalan` yang gugur dalam filter topologi tidak dibuang, melainkan otomatis dialihkan ke kelas alternatif **selain `Jalan` dan `Air`** yang memiliki probabilitas RF tertinggi (`alt_best`).

Peta hasil disimpan sebagai `{kel}_ml_material_map.png` (perpaduan 45% citra halus + 55% warna kelas di dalam ROI, 25% redup di luar ROI).

---

## 8. Agregasi ke Grid 50 m × 50 m & Hasil Lintas 11 Kelurahan

Di akhir proses inferensi tiap kelurahan, seluruh `2.422` petak grid dari `results/04_grid_partitioning/grid_index.csv` diiris pada skala kerja `0.5x` (`x1s, y1s, x2s, y2s`) dan dihitung proporsi piksel di dalam `roi_s` untuk masing-masing dari 8 kelas (`0.0` s.d. `1.0`), ditambah:
- `roof_total_ml` = jumlah proporsi 4 kelas material atap (`Atap_Genteng + Atap_Seng_Cerah + Atap_Seng_Karat + Atap_Asbes_Beton`).
- `dominant_roof_material` = jenis material atap dengan proporsi tertinggi di grid tersebut (`"None"` jika `roof_total_ml == 0`, ditemukan pada `10` grid tepi/air/ruang terbuka; sementara dari `2.412` grid berbangunan: `2.094` didominasi `Atap_Asbes_Beton`, `190` `Atap_Seng_Cerah`, `128` `Atap_Genteng`).

### Tabel Rekap Komposisi Lintas 11 Kelurahan (`ringkasan_bahan_atap_ml.csv`)

| Kelurahan | GSD (cm/px) | Atap Genteng (%) | Atap Seng Cerah (%) | Atap Seng Karat (%) | Atap Asbes/Beton (%) | Jalan (%) | Pohon/Veg (%) | Air (%) | Bayangan/Gang (%) | Waktu Inferensi* (dtk) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Angke** | 19,47 | 10,41 | 13,14 | 0,59 | 35,07 | 17,67 | 11,29 | 1,09 | 10,75 | 63,9 |
| **Duri Selatan** | 13,45 | 9,18 | 15,40 | 1,05 | 37,75 | 16,52 | 5,53 | 0,64 | 13,91 | 1,3 |
| **Duri Utara** | 13,44 | 7,85 | 14,60 | 0,83 | 40,40 | 15,23 | 4,49 | 0,50 | 16,11 | 24,2 |
| **Jembatan Besi** | 15,01 | 6,07 | 11,14 | 0,19 | 39,00 | 17,14 | 9,32 | 3,65 | 13,49 | 26,9 |
| **Jembatan Lima** | 14,98 | 10,43 | 12,51 | 0,25 | 40,93 | 15,09 | 5,91 | 0,04 | 14,84 | 63,7 |
| **Kali Anyar** | 15,17 | 6,95 | 9,57 | 0,09 | 47,44 | 13,53 | 6,68 | 0,06 | 15,67 | 84,4 |
| **Krendang** | 13,58 | 7,45 | 12,03 | 0,12 | 44,59 | 16,39 | 4,39 | 0,09 | 14,93 | 39,8 |
| **Pekojan** | 20,95 | 13,08 | 13,29 | 0,48 | 33,56 | 18,61 | 9,83 | 0,32 | 10,83 | 1,3 |
| **Roa Malaka** | 21,67 | 11,31 | 13,59 | 1,10 | 30,54 | 20,41 | 10,37 | 1,25 | 11,42 | 162,4 |
| **Tambora** | 13,61 | 11,65 | 13,44 | 0,74 | 34,70 | 19,22 | 5,97 | 0,18 | 14,11 | 134,1 |
| **Tanah Sereal** | 30,26 | 10,60 | 12,11 | 0,61 | 40,32 | 18,89 | 4,50 | 1,86 | 11,10 | 1,1 |

*\*Catatan: `Duri Selatan`, `Pekojan`, dan `Tanah Sereal` selesai dalam `1,0–1,3` detik pada tahap inferensi karena fitur segmennya sudah di-cache saat fase pembacaan data latih.*

### Daftar Artefak Keluaran (`results/08_ml_object_detection/`)
1. `ml_evaluation_report.txt` — Laporan 5-Fold OOF CV (`80,39%` Acc, `76,23%` Macro F1).
2. `ml_confusion_matrix.png` — Matriks konfusi OOF + Top-12 *feature importance* Random Forest.
3. `11` file `{kel}_ml_material_map.png` — Peta tematik 8 kelas di seluruh 11 kelurahan.
4. `ringkasan_bahan_atap_ml.csv` — Ringkasan komposisi (%) lintas 11 kelurahan.
5. `tambora_grid_material_08_all.csv` — **Dataset akhir `2.422` grid** siap digabungkan dengan `dist_road_m`, `dist_water_m`, `roof_count` (`07`), dan analisis 8 grid tetangga pada **Tahap `09`** untuk klasifikasi area rawan kebakaran, rawan penyebaran kebakaran, dan tingkat kesulitan evakuasi.
