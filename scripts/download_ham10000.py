"""Download and stage HAM10000 into data/raw/ for AIC380 Lab 3.

Supports:
  1) kagglehub (`kmader/skin-cancer-mnist-ham10000`)
  2) Harvard Dataverse (`doi:10.7910/DVN/DBW86T`, public unauthenticated API)

Places:
  - data/raw/HAM10000_metadata.csv
  - data/raw/HAM10000_images_part_1/
  - data/raw/HAM10000_images_part_2/
"""

from __future__ import annotations

import argparse
import json
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List


def _build_ssl_context() -> ssl.SSLContext:
    """Build an SSL context using certifi CA bundle when available."""
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
KAGGLE_DATASET = "kmader/skin-cancer-mnist-ham10000"
DATAVERSE_PID = "doi:10.7910/DVN/DBW86T"
DATAVERSE_API = "https://dataverse.harvard.edu/api"


def _is_already_staged(raw_dir: Path) -> bool:
    meta = raw_dir / "HAM10000_metadata.csv"
    p1 = raw_dir / "HAM10000_images_part_1"
    p2 = raw_dir / "HAM10000_images_part_2"
    if not (meta.exists() and p1.is_dir() and p2.is_dir()):
        return False
    n1 = sum(1 for f in p1.rglob("*.jpg"))
    n2 = sum(1 for f in p2.rglob("*.jpg"))
    return (n1 + n2) >= 10015


def _extract_flat_images(zip_path: Path, target_dir: Path) -> int:
    """Extract .jpg files from zip into target_dir without nested subfolders."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            filename = Path(member.filename).name
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            dest = target_dir / filename
            with zf.open(member) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
    return extracted


def _copy_images_flat(src_dir: Path, dst_dir: Path) -> int:
    """Copy image files from src_dir (including nested) into dst_dir."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in src_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            shutil.copy2(f, dst_dir / f.name)
            copied += 1
    return copied


def download_via_kagglehub(raw_dir: Path) -> None:
    """Download HAM10000 using kagglehub and stage into data/raw/."""
    try:
        import kagglehub  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Run `pip install kagglehub` or use `--source dataverse`."
        ) from exc

    print(f"Downloading '{KAGGLE_DATASET}' via kagglehub...")
    src_root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"kagglehub cache path: {src_root}")

    meta_candidates = list(src_root.rglob("HAM10000_metadata.csv"))
    if not meta_candidates:
        raise FileNotFoundError(f"HAM10000_metadata.csv not found in {src_root}")
    shutil.copy2(meta_candidates[0], raw_dir / "HAM10000_metadata.csv")

    for part_name in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        part_dirs = [
            p for p in src_root.rglob(part_name)
            if p.is_dir() and any(p.glob("*.jpg"))
        ]
        if not part_dirs:
            part_dirs = [p for p in src_root.rglob(part_name) if p.is_dir()]
        if part_dirs:
            # Take the deepest/image-containing folder to avoid nested duplicates
            chosen = max(part_dirs, key=lambda p: sum(1 for _ in p.glob("*.jpg")))
            n = _copy_images_flat(chosen, raw_dir / part_name)
            print(f"Staged {n} images into {raw_dir / part_name}")
        else:
            zip_candidates = list(src_root.rglob(f"{part_name}.zip"))
            if not zip_candidates:
                raise FileNotFoundError(f"Neither directory nor zip found for {part_name} in {src_root}")
            n = _extract_flat_images(zip_candidates[0], raw_dir / part_name)
            print(f"Extracted {n} images into {raw_dir / part_name}")


def _stream_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "AIC380-Lab3-Downloader/1.0"})
    ctx = _build_ssl_context()
    with urllib.request.urlopen(req, context=ctx) as resp, dest.open("wb") as out:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else 0
        downloaded = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total_bytes > 0:
                pct = 100.0 * downloaded / total_bytes
                print(
                    f"\r  Downloading {dest.name}: {downloaded / (1024**2):.1f} / "
                    f"{total_bytes / (1024**2):.1f} MB ({pct:.1f}%)",
                    end="",
                    flush=True,
                )
        print()


def download_via_dataverse(raw_dir: Path, keep_zips: bool = False) -> None:
    """Download HAM10000 directly from Harvard Dataverse public API."""
    meta_url = f"{DATAVERSE_API}/datasets/:persistentId/?persistentId={DATAVERSE_PID}"
    print(f"Fetching file manifest from Harvard Dataverse ({DATAVERSE_PID})...")
    req = urllib.request.Request(meta_url, headers={"User-Agent": "AIC380-Lab3-Downloader/1.0"})
    with urllib.request.urlopen(req, context=_build_ssl_context()) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    files: List[Dict] = payload["data"]["latestVersion"]["files"]
    by_label = {entry["dataFile"]["filename"]: entry["dataFile"]["id"] for entry in files}

    required_targets = {
        "HAM10000_metadata.csv": None,
        "HAM10000_images_part_1.zip": "HAM10000_images_part_1",
        "HAM10000_images_part_2.zip": "HAM10000_images_part_2",
    }

    for fname, extract_subdir in required_targets.items():
        if fname not in by_label:
            # Handle tab-delimited ingestion renaming on Dataverse if applicable
            alt = fname.replace(".csv", ".tab")
            if alt in by_label:
                file_id = by_label[alt]
            else:
                raise FileNotFoundError(
                    f"Expected file '{fname}' not found in Dataverse manifest: {sorted(by_label.keys())}"
                )
        else:
            file_id = by_label[fname]

        dl_url = f"{DATAVERSE_API}/access/datafile/{file_id}?format=original"
        dest_file = raw_dir / fname
        _stream_download(dl_url, dest_file)

        if extract_subdir is not None:
            out_dir = raw_dir / extract_subdir
            print(f"Extracting {dest_file.name} -> {out_dir}...")
            n = _extract_flat_images(dest_file, out_dir)
            print(f"  Extracted {n} images.")
            if not keep_zips:
                dest_file.unlink(missing_ok=True)


def verify_staged_dataset(raw_dir: Path) -> None:
    meta = raw_dir / "HAM10000_metadata.csv"
    p1 = raw_dir / "HAM10000_images_part_1"
    p2 = raw_dir / "HAM10000_images_part_2"
    n1 = sum(1 for f in p1.glob("*.jpg")) if p1.is_dir() else 0
    n2 = sum(1 for f in p2.glob("*.jpg")) if p2.is_dir() else 0
    print("\n" + "=" * 60)
    print("HAM10000 STAGING VERIFICATION")
    print("=" * 60)
    print(f"Metadata CSV : {meta} (exists={meta.exists()})")
    print(f"Part 1       : {p1} ({n1} jpgs)")
    print(f"Part 2       : {p2} ({n2} jpgs)")
    print(f"Total images : {n1 + n2}")
    print("=" * 60)
    if not meta.exists() or (n1 + n2) == 0:
        raise RuntimeError("HAM10000 staging failed.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download HAM10000 into data/raw/ via kagglehub or Harvard Dataverse."
    )
    parser.add_argument(
        "--source",
        choices=["auto", "kagglehub", "dataverse"],
        default="auto",
        help="Download backend (default: auto tries kagglehub, then Harvard Dataverse).",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=str(DEFAULT_RAW_DIR),
        help="Destination directory (default: data/raw).",
    )
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="Keep downloaded zip archives when using Harvard Dataverse.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if HAM10000 appears staged.",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if _is_already_staged(raw_dir) and not args.force:
        print(f"HAM10000 already staged in '{raw_dir}'. Use --force to re-download.")
        verify_staged_dataset(raw_dir)
        return

    if args.source == "kagglehub":
        download_via_kagglehub(raw_dir)
    elif args.source == "dataverse":
        download_via_dataverse(raw_dir, keep_zips=args.keep_zips)
    else:
        try:
            download_via_kagglehub(raw_dir)
        except Exception as exc:
            print(f"kagglehub unavailable/failed ({exc}). Falling back to Harvard Dataverse...")
            download_via_dataverse(raw_dir, keep_zips=args.keep_zips)

    verify_staged_dataset(raw_dir)


if __name__ == "__main__":
    main()
