"""
Download and verify the INRIA TexMex SIFT and GIST ANN benchmark datasets.

Datasets:
- SIFT (1M base, 100K learn, 10K query, 128D):
  ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
- GIST (1M base, 500K learn, 1K query, 960D):
  ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz

Extracted into data/sift/ and data/gist/ (ignored by git via .gitignore).
Also provides read_fvecs / read_ivecs helpers for loading TexMex binary vectors.
"""

import argparse
import os
import shutil
import struct
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np


DATASETS = {
    "sift": {
        "url": "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz",
        "subdir": "sift",
        "dim": 128,
        "expected_files": [
            "sift_base.fvecs",
            "sift_learn.fvecs",
            "sift_query.fvecs",
            "sift_groundtruth.ivecs",
        ],
    },
    "gist": {
        "url": "ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz",
        "subdir": "gist",
        "dim": 960,
        "expected_files": [
            "gist_base.fvecs",
            "gist_learn.fvecs",
            "gist_query.fvecs",
            "gist_groundtruth.ivecs",
        ],
    },
}


def inspect_vecs_header(filepath):
    """
    Reads the first vector dimension/length and validates file alignment
    without loading the full file into memory.
    Returns (count, dim).
    """
    path = Path(filepath)
    file_size = path.stat().st_size
    if file_size < 4:
        raise ValueError(f"File {path} is too small ({file_size} bytes) to be valid .fvecs/.ivecs.")

    with open(path, "rb") as f:
        (dim,) = struct.unpack("<i", f.read(4))

    if dim <= 0:
        raise ValueError(f"Invalid vector dimension {dim} in {path}.")

    row_bytes = 4 * (1 + dim)
    if file_size % row_bytes != 0:
        raise ValueError(
            f"Corrupt .fvecs/.ivecs alignment in {path}: "
            f"size={file_size} is not divisible by row_bytes={row_bytes} (dim={dim})."
        )
    return file_size // row_bytes, dim


def read_fvecs(filepath, max_rows=None):
    """Reads an INRIA TexMex .fvecs file into a float32 NumPy array of shape (N, d)."""
    n_rows, dim = inspect_vecs_header(filepath)
    count = n_rows if max_rows is None else min(n_rows, max_rows)
    raw = np.fromfile(filepath, dtype=np.int32, count=count * (dim + 1))
    arr = raw.reshape(count, dim + 1)
    if not np.all(arr[:, 0] == dim):
        raise ValueError(f"Inconsistent vector dimensions in {filepath}.")
    return arr[:, 1:].view(np.float32).copy()


def read_ivecs(filepath, max_rows=None):
    """Reads an INRIA TexMex .ivecs file into an int32 NumPy array of shape (N, k)."""
    n_rows, dim = inspect_vecs_header(filepath)
    count = n_rows if max_rows is None else min(n_rows, max_rows)
    raw = np.fromfile(filepath, dtype=np.int32, count=count * (dim + 1))
    arr = raw.reshape(count, dim + 1)
    if not np.all(arr[:, 0] == dim):
        raise ValueError(f"Inconsistent vector lengths in {filepath}.")
    return arr[:, 1:].copy()


def _download_with_progress(url, dest_path):
    """Downloads a URL to a .part temp file with periodic progress logging, then renames atomically."""
    dest_path = Path(dest_path)
    part_path = dest_path.with_name(dest_path.name + ".part")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading: {url}")
    print(f"Destination: {dest_path}")

    start_time = time.perf_counter()
    last_log_time = start_time
    downloaded = 0
    chunk_size = 1024 * 1024  # 1 MiB

    with urllib.request.urlopen(url, timeout=60) as response, open(part_path, "wb") as out_file:
        total_header = response.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else None

        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)

            now = time.perf_counter()
            if now - last_log_time >= 2.0:
                elapsed = max(1e-6, now - start_time)
                speed_mb = (downloaded / (1024 * 1024)) / elapsed
                dl_mb = downloaded / (1024 * 1024)
                if total_bytes:
                    total_mb = total_bytes / (1024 * 1024)
                    pct = 100.0 * downloaded / total_bytes
                    print(f"  {dl_mb:7.1f} / {total_mb:7.1f} MB ({pct:5.1f}%) | {speed_mb:5.2f} MB/s", flush=True)
                else:
                    print(f"  {dl_mb:7.1f} MB downloaded | {speed_mb:5.2f} MB/s", flush=True)
                last_log_time = now

    os.replace(part_path, dest_path)
    elapsed = max(1e-6, time.perf_counter() - start_time)
    dl_mb = downloaded / (1024 * 1024)
    print(f"  Download complete: {dl_mb:.1f} MB in {elapsed:.1f}s ({dl_mb / elapsed:.2f} MB/s)")


def _safe_extract_tar_gz(archive_path, extract_dir):
    """Safely extracts a .tar.gz archive, guarding against path traversal."""
    extract_dir = Path(extract_dir).resolve()
    extract_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {archive_path.name} -> {extract_dir} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            target = (extract_dir / member.name).resolve()
            if target != extract_dir and extract_dir not in target.parents:
                raise RuntimeError(f"Unsafe tar member path detected: {member.name}")
        tar.extractall(path=extract_dir)


def _verify_dataset(dataset_dir, expected_files):
    """Verifies all expected files exist and have valid .fvecs/.ivecs headers."""
    dataset_dir = Path(dataset_dir)
    summary = []
    for fname in expected_files:
        fpath = dataset_dir / fname
        if not fpath.exists():
            return False, []
        count, dim = inspect_vecs_header(fpath)
        summary.append((fname, count, dim))
    return True, summary


def fetch_dataset(name, data_dir="data", keep_archives=False, force=False):
    spec = DATASETS[name]
    data_root = Path(data_dir)
    target_dir = data_root / spec["subdir"]
    archive_name = spec["url"].rsplit("/", 1)[-1]
    archive_path = data_root / archive_name

    print("\n" + "=" * 72)
    print(f"DATASET: {name.upper()} (d={spec['dim']})")
    print("=" * 72)

    if not force:
        try:
            ok, summary = _verify_dataset(target_dir, spec["expected_files"])
            if ok:
                print(f"Already present and verified in {target_dir}:")
                for fname, count, dim in summary:
                    print(f"  - {fname:<26} : {count:>9,} vectors x {dim}")
                return
        except Exception:
            pass

    if force and target_dir.exists():
        print(f"Removing existing directory {target_dir} (--force)...")
        shutil.rmtree(target_dir)

    if force or not archive_path.exists():
        _download_with_progress(spec["url"], archive_path)
    else:
        print(f"Using existing archive: {archive_path}")

    _safe_extract_tar_gz(archive_path, data_root)

    ok, summary = _verify_dataset(target_dir, spec["expected_files"])
    if not ok:
        raise RuntimeError(f"Extraction finished, but expected files are missing in {target_dir}.")

    print(f"Verified extracted files in {target_dir}:")
    for fname, count, dim in summary:
        print(f"  - {fname:<26} : {count:>9,} vectors x {dim}")

    if not keep_archives and archive_path.exists():
        archive_path.unlink()
        print(f"Removed archive {archive_path.name} to save disk space (use --keep-archives to retain).")


def main():
    parser = argparse.ArgumentParser(description="Download INRIA TexMex SIFT and GIST ANN datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS.keys()),
        default=["sift", "gist"],
        help="Datasets to download (default: sift gist).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root data directory for extraction (default: data).",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep .tar.gz archives after extraction.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if files already exist.",
    )
    args = parser.parse_args()

    for name in args.datasets:
        fetch_dataset(
            name=name,
            data_dir=args.data_dir,
            keep_archives=args.keep_archives,
            force=args.force,
        )

    print("\nAll requested datasets are ready.")


if __name__ == "__main__":
    main()
