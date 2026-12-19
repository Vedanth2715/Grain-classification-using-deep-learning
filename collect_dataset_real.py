#!/usr/bin/env python3
"""
Real-image dataset collection script for the Grain Classification System.

Unlike collect_dataset.py (which falls back to procedurally-generated
synthetic images when downloads fail), this script only uses REAL,
publicly licensed photographs:

  - Wheat, Maize, Rice  -> GrainSet (Fan et al., 2023, Nature Scientific
                            Data), CC BY 4.0, hosted on Figshare.
                            https://github.com/hellodfan/GrainSet
  - Barley, Oats        -> Real photographs pulled from Wikimedia Commons
                            (all CC-licensed / public domain files only).
                            Public datasets with 1000+ unique real barley
                            or oat kernel photos do not exist publicly, so
                            after collecting every usable real photo we can
                            find, we pad the remainder up to the target
                            count using the SAME augmentation pipeline as
                            collect_dataset.py (rotation/flip/zoom/brightness)
                            applied to the real seed photos only -- never
                            to procedurally-drawn fakes.

Every saved file is prefixed so you always know its provenance:
  real_XXXXX.jpg  -> an original downloaded photograph
  aug_XXXXX.jpg   -> an augmented derivative of a real photograph

Usage:
    python collect_dataset_real.py
    python collect_dataset_real.py --target-per-class 1000
    python collect_dataset_real.py --classes Barley Oats   # only redo these
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import CLASS_NAMES, DATASET_DIR, TARGET_IMAGES_PER_CLASS
from src.utils.logging_setup import setup_logging

logger = setup_logging("collect_dataset_real")

TMP_DIR = PROJECT_ROOT / ".dataset_download_tmp"

# GrainSet (CC BY 4.0) Figshare article IDs -- see https://github.com/hellodfan/GrainSet
GRAINSET_ARTICLES = {
    "Wheat": 22992317,
    "Maize": 22987562,
    "Rice": 22987292,
}

# Wikimedia Commons search queries used to find real barley/oat kernel photos.
WIKIMEDIA_QUERIES = {
    "Barley": [
        "barley grains", "barley kernels", "Hordeum vulgare seeds", "barley seeds closeup",
        "barley grain macro", "pearl barley", "malting barley grains",
    ],
    "Oats": [
        "oat grains", "oat kernels", "Avena sativa seeds", "oats seeds closeup",
        "oat grain macro", "rolled oats grain", "whole oats",
    ],
}

HEADERS = {"User-Agent": "GrainClassificationProject/1.0 (educational use; contact via project repo)"}


# --------------------------------------------------------------------------
# Generic HTTP helpers
# --------------------------------------------------------------------------

def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as resp:
        content_type = resp.headers.get("Content-Type", "")
        if "html" in content_type.lower():
            raise RuntimeError(
                f"Expected a file download from {url} but got an HTML page "
                f"(Content-Type: {content_type}). The link may have redirected "
                f"to an error/login page instead of the actual file."
            )
        total = int(resp.headers.get("Content-Length", 0))
        written = 0
        with open(tmp_dest, "wb") as f:
            pbar = tqdm(total=total, unit="B", unit_scale=True, desc=dest.name)
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
                pbar.update(len(chunk))
            pbar.close()

    if written == 0:
        tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded 0 bytes from {url}")

    tmp_dest.replace(dest)


def download_image_array(url: str, timeout: int = 45, max_retries: int = 2) -> np.ndarray | None:
    for attempt in range(max_retries):
        time.sleep(2.5)  # proactive pacing -- Wikimedia's CDN throttles bursty bot traffic hard
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            image = Image.open(io.BytesIO(data)).convert("RGB")
            return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries - 1:
                logger.warning("Rate limited on %s, backing off 20s...", url)
                time.sleep(20)
                continue
            logger.warning("Failed to download %s: %s", url, exc)
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to download %s: %s", url, exc)
            return None
    return None


# --------------------------------------------------------------------------
# GrainSet (Wheat / Maize / Rice) via Figshare
# --------------------------------------------------------------------------

def figshare_zip_url(article_id: int) -> tuple[str, str]:
    """Return (download_url, filename) for the zip file of a Figshare article."""
    meta = http_get_json(f"https://api.figshare.com/v2/articles/{article_id}")
    for file_entry in meta.get("files", []):
        if file_entry["name"].lower().endswith(".zip"):
            return file_entry["download_url"], file_entry["name"]
    raise RuntimeError(f"No zip file found for Figshare article {article_id}")


def collect_grainset_class(class_name: str, target_count: int) -> int:
    article_id = GRAINSET_ARTICLES[class_name]
    logger.info("Fetching Figshare metadata for %s (article %s)...", class_name, article_id)
    url, fname = figshare_zip_url(article_id)

    zip_path = TMP_DIR / fname

    def _fresh_download() -> None:
        logger.info("Downloading %s (this is the full archive; only %d images will be kept) ...",
                     fname, target_count)
        download_file(url, zip_path)

    if not zip_path.exists():
        _fresh_download()
    elif not zipfile.is_zipfile(zip_path):
        logger.warning("Cached %s is corrupt/incomplete (likely from an interrupted earlier run). "
                        "Deleting and re-downloading.", fname)
        zip_path.unlink(missing_ok=True)
        _fresh_download()
    else:
        logger.info("%s already downloaded and verified, reusing.", fname)

    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(
            f"Downloaded {fname} is still not a valid zip after re-download. "
            f"Check your internet connection / that {url} is reachable, then delete "
            f"{zip_path} and try again."
        )

    out_dir = DATASET_DIR / class_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample member names directly from the zip index -- never extract the whole archive.
    with zipfile.ZipFile(zip_path) as zf:
        members = [
            m for m in zf.namelist()
            if Path(m).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and not m.endswith("/")
        ]
        if not members:
            raise RuntimeError(f"No images found inside {fname}")

        logger.info("Archive contains %d images. Sampling %d.", len(members), target_count)
        random.seed(42)
        sample = random.sample(members, min(target_count, len(members)))

        saved = 0
        for i, member in enumerate(tqdm(sample, desc=f"Saving {class_name}")):
            data = zf.read(member)
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, (224, 224))
            cv2.imwrite(str(out_dir / f"real_{i:05d}.jpg"), img)
            saved += 1

    # Free the disk space -- we only needed the sample, not the full archive.
    zip_path.unlink(missing_ok=True)
    logger.info("Deleted %s to free disk space (kept only the %d sampled images).", fname, saved)

    return saved


# --------------------------------------------------------------------------
# Barley / Oats via Wikimedia Commons (real photos) + augmentation top-up
# --------------------------------------------------------------------------

def search_wikimedia_images(query: str, limit: int = 80, thumb_width: int = 400) -> list[str]:
    """Return THUMBNAIL image URLs from Wikimedia Commons for a search query.

    We deliberately request thumbnails (iiurlwidth) rather than full-resolution
    originals: some Commons files are huge (multi-MB historical scans), and
    hammering the original-file CDN quickly triggers a 429 rate limit, per
    Wikimedia's own guidance. Thumbnails are plenty for 224x224 training input.
    """
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": "6",  # File namespace
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": str(thumb_width),
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    try:
        data = http_get_json(url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Wikimedia search failed for %r: %s", query, exc)
        return []

    urls = []
    pages = data.get("query", {}).get("pages", {})
    BLOCKED_KEYWORDS = (
        "field", "disease", "diseases", "plant", "plants", "catalogue", "catalog",
        "book", "diagram", "chart", "map", "label", "illustration", "poster",
        "postcard", "stamp", "logo", "advert",
    )
    for page in pages.values():
        title = page.get("title", "").lower()
        if any(kw in title for kw in BLOCKED_KEYWORDS):
            continue
        for info in page.get("imageinfo", []):
            mime = info.get("mime", "")
            width, height = info.get("width", 0), info.get("height", 0)
            if mime not in {"image/jpeg", "image/png"} or width < 200 or height < 200:
                continue
            # Prefer the thumbnail URL if Commons generated one; fall back to original.
            urls.append(info.get("thumburl") or info["url"])
    return urls


def augment_image(image: np.ndarray, seed: int) -> np.ndarray:
    """Same augmentation strategy as collect_dataset.py, applied to REAL seed photos only."""
    rng = np.random.default_rng(seed)
    augmented = image.copy()

    angle = rng.uniform(-30, 30)
    h, w = augmented.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    augmented = cv2.warpAffine(augmented, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    factor = rng.uniform(0.7, 1.3)
    augmented = np.clip(augmented.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    if rng.random() > 0.5:
        augmented = cv2.flip(augmented, 1)

    if rng.random() > 0.5:
        scale = rng.uniform(0.8, 1.0)
        new_h, new_w = int(h * scale), int(w * scale)
        start_y, start_x = (h - new_h) // 2, (w - new_w) // 2
        cropped = augmented[start_y:start_y + new_h, start_x:start_x + new_w]
        augmented = cv2.resize(cropped, (w, h))

    if rng.random() > 0.8:
        augmented = cv2.GaussianBlur(augmented, (3, 3), 0)

    return augmented


def collect_wikimedia_class(class_name: str, target_count: int, max_real_attempts: int = 35) -> tuple[int, int]:
    out_dir = DATASET_DIR / class_name
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_images: list[np.ndarray] = []
    seen_urls: set[str] = set()
    attempts = 0

    logger.info(
        "Fetching real %s photos from Wikimedia Commons at ~2.5s/request (deliberately slow "
        "to avoid rate limiting). This will take a few minutes -- that's expected, not stuck.",
        class_name,
    )
    for query in WIKIMEDIA_QUERIES[class_name]:
        if attempts >= max_real_attempts:
            break
        logger.info("Searching Wikimedia Commons for %r ...", query)
        for url in search_wikimedia_images(query, limit=20):
            if attempts >= max_real_attempts:
                break
            if url in seen_urls:
                continue
            seen_urls.add(url)
            attempts += 1
            img = download_image_array(url)
            if img is not None:
                seed_images.append(img)
        time.sleep(1)  # brief pause between search queries

    real_count = 0
    for i, img in enumerate(tqdm(seed_images, desc=f"Saving real {class_name} photos")):
        resized = cv2.resize(img, (224, 224))
        cv2.imwrite(str(out_dir / f"real_{i:05d}.jpg"), resized)
        real_count += 1

    logger.info("Collected %d real %s photos from Wikimedia Commons.", real_count, class_name)

    if real_count == 0:
        logger.error(
            "No real %s photos could be downloaded. Place a few real photos manually "
            "in %s and re-run with --classes %s to augment them up to %d.",
            class_name, out_dir, class_name, target_count,
        )
        return 0, 0

    aug_count = 0
    aug_idx = 0
    pbar = tqdm(total=target_count - real_count, desc=f"Augmenting {class_name}")
    while real_count + aug_count < target_count:
        base = seed_images[aug_idx % len(seed_images)]
        augmented = augment_image(base, seed=aug_idx)
        cv2.imwrite(str(out_dir / f"aug_{aug_count:05d}.jpg"), cv2.resize(augmented, (224, 224)))
        aug_count += 1
        aug_idx += 1
        pbar.update(1)
    pbar.close()

    return real_count, aug_count


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def collect_dataset(target_per_class: int, classes: list[str]) -> None:
    TMP_DIR.mkdir(exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}
    for class_name in classes:
        logger.info("=== %s ===", class_name)
        if class_name in GRAINSET_ARTICLES:
            saved = collect_grainset_class(class_name, target_per_class)
            summary[class_name] = {"real": saved, "augmented": 0}
        elif class_name in WIKIMEDIA_QUERIES:
            real, aug = collect_wikimedia_class(class_name, target_per_class)
            summary[class_name] = {"real": real, "augmented": aug}
        else:
            logger.warning("No source configured for class %r, skipping.", class_name)

    logger.info("Dataset collection complete.")
    for cls, counts in summary.items():
        logger.info("  %-8s real=%-5d augmented=%-5d total=%d",
                     cls, counts["real"], counts["augmented"], counts["real"] + counts["augmented"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect REAL grain classification dataset")
    parser.add_argument("--target-per-class", type=int, default=TARGET_IMAGES_PER_CLASS)
    parser.add_argument("--classes", nargs="+", default=CLASS_NAMES,
                         help="Subset of classes to (re)collect, e.g. --classes Barley Oats")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collect_dataset(target_per_class=args.target_per_class, classes=args.classes)


if __name__ == "__main__":
    main()
