# Perbandingan Eksperimen OBIA + Random Forest (Saran 1, 2, 3A, 3B, 3C)

| Experiment | Features | GT_Segments | 8-Class CV Acc (%) | 8-Class Macro F1 (%) | Seng Karat F1 | Air F1 | 5-Class Grouped Acc (%) | 5-Class Grouped Macro F1 (%) | Runtime (s) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exp 1: 8-Class Material Baseline (38 Features) | 38 | 772 | 73.97 | 69.65 | 0.1739 | 0.6988 | 83.16 | 79.85 | 16.52 | Baseline 38 fitur identik Tahap 08; 4 material atap dipertahankan untuk pemodelan sebaran api. |
| Exp 2: Baseline + MBI/MSI + GLCM (47 Features) | 47 | 772 | 73.97 | 68.89 | 0.0952 | 0.7381 | 83.42 | 80.8 | 16.06 | Menambahkan MBI/MSI multi-skala 4-arah (Huang & Zhang 2012) + 5 fitur GLCM per segmen (Kuffer et al. 2016). |
| Exp 3A: Self-Training Pseudo-Labeling (47 Features) | 47 | 772 | 73.96 | 69.32 | 0.1231 | 0.7317 | 83.42 | 80.81 | 26.51 | Teacher-Student self-training (conf>=0.85, max 80/kelas, bobot 0.4) tanpa kebocoran validasi + active sampling ke Tanah Sereal. |
| Exp 3B: Weak-Label Filtering & Material Refinement (47 Features) | 47 | 772 | 74.22 | 69.64 | 0.1515 | 0.7294 | 83.68 | 80.8 | 14.51 | Mode=demo_structural_weak_06_07. Erosi masker lemah + filter persetujuan Teacher RF (conf>=0.70) untuk disambiguasi 4 material atap. |
| Exp 3C: Edge-Aware Segmentation (classical_mbi_felzenszwalb, 47 Features) | 47 | 760 | 79.87 | 74.6 | 0.2899 | 0.7 | 88.68 | 83.29 | 82.25 | Segmentasi berbasis batas objek (classical_mbi_felzenszwalb, 20340 objek) menggantikan grid SLIC reguler, dievaluasi dengan 47 fitur. |
