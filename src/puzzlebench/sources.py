"""Load square source crops for each image domain.

Every loader yields (source_id, HxWx3 uint8 array) with H == W == size.
Crops are chosen deterministically from a seed so the dataset is reproducible.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def _square_crop(img, size, rng, scale_short_to=None, center=False):
    if scale_short_to is not None:
        s = scale_short_to / min(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)
    if min(img.size) < size:
        s = size / min(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)
    W, H = img.size
    if center:
        x0, y0 = (W - size) // 2, (H - size) // 2
    else:
        x0 = int(rng.integers(0, W - size + 1))
        y0 = int(rng.integers(0, H - size + 1))
    return np.asarray(img.crop((x0, y0, x0 + size, y0 + size)).convert("RGB"))


def natural(n, size, seed=0):
    """DIV2K validation set (100 high-resolution photographs). Images are
    downscaled so a crop keeps scene-level context."""
    rng = np.random.default_rng(seed)
    files = sorted((RAW / "div2k" / "DIV2K_valid_HR").glob("*.png"))
    for f in rng.permutation(files)[:n]:
        img = Image.open(f)
        yield f"div2k/{f.stem}", _square_crop(img, size, rng, scale_short_to=int(size * 1.25))


def _parquet_images(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    return t.column("image").to_pylist(), t


def histology(n, size, seed=0):
    """LC25000 (lung and colon H&E, 768x768). One crop per image."""
    rng = np.random.default_rng(seed)
    imgs, _ = _parquet_images(RAW / "lc25000_0.parquet")
    for i in rng.permutation(len(imgs))[:n]:
        img = Image.open(io.BytesIO(imgs[i]["bytes"]))
        yield f"lc25000/{i}", _square_crop(img, size, rng)


def oct(n, size, seed=0):
    """Kermany 2018 retinal OCT B-scans (test split, 4 classes balanced).
    Height is scaled to the crop size and the crop is centred horizontally so
    the full retinal depth, with its fixed layer order, is visible."""
    rng = np.random.default_rng(seed)
    imgs, t = _parquet_images(RAW / "oct_test.parquet")
    labels = t.column("label").to_pylist()
    order = rng.permutation(len(imgs))
    # balance classes
    per = {}
    for i in order:
        per.setdefault(labels[i], []).append(i)
    picked = [i for group in zip(*per.values()) for i in group][:n]
    for i in picked:
        img = Image.open(io.BytesIO(imgs[i]["bytes"])).convert("RGB")
        yield f"oct/{i}", _square_crop(img, size, rng, scale_short_to=size, center=True)


def fluorescence(n, size, seed=0):
    """BBBC039 (U2OS nuclei, Hoechst, 16-bit 696x520). Contrast-stretched per
    image to the 0.5-99.8 percentile range and shown in greyscale."""
    rng = np.random.default_rng(seed)
    files = sorted((RAW / "bbbc039").glob("*/*.tif"))
    for f in rng.permutation(files)[:n]:
        a = np.asarray(Image.open(f)).astype(np.float32)
        lo, hi = np.percentile(a, [0.5, 99.8])
        a = np.clip((a - lo) / max(hi - lo, 1), 0, 1) ** 0.8
        img = Image.fromarray((a * 255).astype(np.uint8)).convert("RGB")
        yield f"bbbc039/{f.stem[:20]}", _square_crop(img, size, rng, scale_short_to=size)


DOMAINS = {"natural": natural, "histology": histology, "oct": oct,
           "fluorescence": fluorescence}
