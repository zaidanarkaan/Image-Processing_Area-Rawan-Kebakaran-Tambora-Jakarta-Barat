"""Aggregate and compare summary.json across all OBIA experiments."""

import json
import pandas as pd

from common_obia import EXP_OUT_DIR

EXP_FOLDERS = [
    "exp1_baseline",
    "exp2_mbi_glcm",
    "exp3a_self_training",
    "exp3b_osm_weaklabel",
    "exp3c_sam_segmentation",
]


def main():
    rows = []
    for folder in EXP_FOLDERS:
        sum_path = EXP_OUT_DIR / folder / "summary.json"
        if not sum_path.exists():
            print(f"[Skip] {sum_path} not found")
            continue
        data = json.loads(sum_path.read_text(encoding="utf-8"))
        rows.append({
            "Experiment": data["exp_name"],
            "Folder": folder,
            "Features": data["n_features"],
            "GT_Segments": data["n_unique_segments"],
            "8-Class CV Acc (%)": round(data["cv_acc_mean"] * 100.0, 2),
            "8-Class Macro F1 (%)": round(data["cv_macro_f1_mean"] * 100.0, 2),
            "Seng Karat F1": data["seng_karat_f1"],
            "Air F1": data["air_f1"],
            "5-Class Grouped Acc (%)": round(data["grouped_5_acc"] * 100.0, 2),
            "5-Class Grouped Macro F1 (%)": round(data["grouped_5_macro_f1"] * 100.0, 2),
            "Runtime (s)": data.get("runtime_sec", "-"),
            "Notes": data.get("notes", ""),
        })

    if not rows:
        raise RuntimeError("Tidak ada summary.json yang ditemukan di results/experiments/")

    df = pd.DataFrame(rows)
    csv_out = EXP_OUT_DIR / "comparison_summary.csv"
    md_out = EXP_OUT_DIR / "comparison_summary.md"
    df.to_csv(csv_out, index=False)

    # Build clean markdown table manually (avoids optional tabulate dependency)
    cols = [
        "Experiment",
        "Features",
        "GT_Segments",
        "8-Class CV Acc (%)",
        "8-Class Macro F1 (%)",
        "Seng Karat F1",
        "Air F1",
        "5-Class Grouped Acc (%)",
        "5-Class Grouped Macro F1 (%)",
        "Runtime (s)",
        "Notes",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = []
    for _, r in df.iterrows():
        vals = [str(r[c]).replace("|", "/") for c in cols]
        body.append("| " + " | ".join(vals) + " |")
    md_text = "# Perbandingan Eksperimen OBIA + Random Forest (Saran 1, 2, 3A, 3B, 3C)\n\n" + "\n".join([header, sep] + body) + "\n"
    md_out.write_text(md_text, encoding="utf-8")

    print("\n=== PERBANDINGAN HASIL EKSPERIMEN ===")
    print(df.drop(columns=["Folder", "Notes"]).to_string(index=False))
    print(f"\nSaved: {csv_out}")
    print(f"Saved: {md_out}")


if __name__ == "__main__":
    main()
