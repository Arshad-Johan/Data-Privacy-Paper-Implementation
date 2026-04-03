"""
Data download script for UCI datasets used in the paper.
Downloads Wisconsin Breast Cancer and Abalone datasets.
"""
import urllib.request
import os
import csv

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

BREAST_CANCER_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data"
ABALONE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"

BREAST_CANCER_COLUMNS = [
    "id", "clump_thickness", "uniformity_cell_size", "uniformity_cell_shape",
    "marginal_adhesion", "single_epithelial_cell_size", "bare_nuclei",
    "bland_chromatin", "normal_nucleoli", "mitoses", "class"
]

ABALONE_COLUMNS = [
    "sex", "length", "diameter", "height", "whole_weight",
    "shucked_weight", "viscera_weight", "shell_weight", "rings"
]


def download_file(url, filepath):
    """Download a file from URL if it doesn't exist."""
    if os.path.exists(filepath):
        print(f"  [SKIP] {os.path.basename(filepath)} already exists.")
        return
    print(f"  [DOWNLOADING] {url}")
    urllib.request.urlretrieve(url, filepath)
    print(f"  [SAVED] {filepath}")


def convert_to_csv(raw_path, csv_path, columns):
    """Convert raw UCI data to proper CSV with headers."""
    with open(raw_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for line in lines:
            writer.writerow(line.split(','))
    print(f"  [CONVERTED] {csv_path} ({len(lines)} records)")


def download_all():
    """Download and prepare all datasets."""
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=== Downloading Wisconsin Breast Cancer Dataset ===")
    raw_bc = os.path.join(DATA_DIR, "breast_cancer_raw.data")
    csv_bc = os.path.join(DATA_DIR, "breast_cancer.csv")
    download_file(BREAST_CANCER_URL, raw_bc)
    if not os.path.exists(csv_bc):
        convert_to_csv(raw_bc, csv_bc, BREAST_CANCER_COLUMNS)

    print("\n=== Downloading Abalone Dataset ===")
    raw_ab = os.path.join(DATA_DIR, "abalone_raw.data")
    csv_ab = os.path.join(DATA_DIR, "abalone.csv")
    download_file(ABALONE_URL, raw_ab)
    if not os.path.exists(csv_ab):
        convert_to_csv(raw_ab, csv_ab, ABALONE_COLUMNS)

    print("\n[DONE] All datasets ready.")


if __name__ == "__main__":
    download_all()
