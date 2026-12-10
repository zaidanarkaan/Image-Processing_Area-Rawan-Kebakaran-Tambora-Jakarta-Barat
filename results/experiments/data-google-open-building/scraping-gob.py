"""Filter Google Open Buildings S2 tile CSV (14+ GB) for Kecamatan Tambora safely.

Uses low-memory binary streaming (< 20 MB RAM) instead of loading the entire
14 GB CSV into pandas RAM. Supports both `.csv` and `.csv.gz` inputs.
"""

import argparse
import gzip
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# Bounding box Kecamatan Tambora, Jakarta Barat (diberi buffer kecil agar tepi Tanah Sereal / Angke tidak terpotong)
MIN_LON, MAX_LON = 106.7850, 106.8160
MIN_LAT, MAX_LAT = -6.1650, -6.1300


def open_binary(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb", buffering=4 * 1024 * 1024)


def filter_tambora(input_path: Path, output_path: Path, min_conf: float = 0.75) -> int:
    if not input_path.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {input_path}")

    t0 = time.time()
    matched = 0
    total_rows = 0

    # Prefix b"-6.1" selalu cocok untuk seluruh lintang dalam [-6.1650, -6.1300]
    lat_prefix = b"-6.1"

    with open_binary(input_path) as fin, output_path.open("wb", buffering=1024 * 1024) as fout:
        header = fin.readline()
        if not header:
            raise ValueError(f"File kosong: {input_path}")
        fout.write(header)

        for line in fin:
            total_rows += 1
            if total_rows % 5_000_000 == 0:
                print(
                    f"  Dipindai {total_rows:,} baris | Cocok Tambora: {matched:,} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

            # Fast pre-filter (membuang >99% baris di luar lintang Jakarta)
            if not line.startswith(lat_prefix):
                continue

            parts = line.split(b",", 4)
            if len(parts) < 5:
                continue

            try:
                lat = float(parts[0])
                lon = float(parts[1])
                conf = float(parts[3])
            except ValueError:
                continue

            if MIN_LAT <= lat <= MAX_LAT and MIN_LON <= lon <= MAX_LON and conf >= min_conf:
                fout.write(line)
                matched += 1

    dt = time.time() - t0
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"Selesai dalam {dt:.1f}s! Dipindai {total_rows:,} baris -> "
        f"Total bangunan Tambora (conf >= {min_conf}): {matched:,} ({size_mb:.2f} MB)"
    )
    print(f"Output disimpan ke: {output_path}")
    return matched


def main():
    parser = argparse.ArgumentParser(description="Stream-filter Google Open Buildings CSV for Kecamatan Tambora")
    parser.add_argument("--input", type=Path, default=SCRIPT_DIR / "2e7_buildings.csv", help="Path input .csv / .csv.gz")
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "open_buildings_tambora_jakarta.csv",
        help="Path output CSV khusus Tambora",
    )
    parser.add_argument("--min-conf", type=float, default=0.75, help="Ambang confidence minimal (default 0.75)")
    args = parser.parse_args()

    filter_tambora(args.input, args.output, min_conf=args.min_conf)


if __name__ == "__main__":
    main()
