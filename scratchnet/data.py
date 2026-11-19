"""MNIST loading and data augmentation (NumPy only)."""

from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np

MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def _parse_idx(raw: bytes) -> np.ndarray:
    dims = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(dims))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


def load_mnist(cache: Path = Path("data")) -> dict[str, np.ndarray]:
    """Return uint8 images (N, 28, 28) and labels, downloading once into `cache`."""
    cache.mkdir(exist_ok=True)
    npz = cache / "mnist.npz"
    if not npz.exists():
        arrays = {}
        for key, name in FILES.items():
            with urllib.request.urlopen(MIRROR + name, timeout=60) as r:
                arrays[key] = _parse_idx(gzip.decompress(r.read()))
        np.savez_compressed(npz, **arrays)
    with np.load(npz) as f:
        return {k: f[k] for k in FILES}


def to_input(images: np.ndarray) -> np.ndarray:
    """uint8 (N, 28, 28) -> float32 (N, 1, 28, 28) scaled to [0, 1]."""
    return (images.astype(np.float32) / 255.0)[:, None]


def augment(x: np.ndarray, rng: np.random.Generator, max_rot: float = 12, max_shift: float = 2.5,
            scale: tuple[float, float] = (0.88, 1.12)) -> np.ndarray:
    """Random rotation, scaling and translation of a batch (N, 1, 28, 28) with bilinear sampling.

    Drawings in the browser are never as neatly centred as MNIST, so this makes the network
    tolerant of small differences in position, size and slant.
    """
    n, _, h, w = x.shape
    ang = np.deg2rad(rng.uniform(-max_rot, max_rot, n))
    s = rng.uniform(*scale, n)
    tx, ty = rng.uniform(-max_shift, max_shift, (2, n))
    cos, sin = np.cos(ang) / s, np.sin(ang) / s
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    # Inverse map: for each output pixel, find where it comes from in the input.
    xo, yo = xs[None] - cx - tx[:, None, None], ys[None] - cy - ty[:, None, None]
    src_x = cos[:, None, None] * xo + sin[:, None, None] * yo + cx
    src_y = -sin[:, None, None] * xo + cos[:, None, None] * yo + cy
    x0, y0 = np.floor(src_x).astype(int), np.floor(src_y).astype(int)
    fx, fy = src_x - x0, src_y - y0
    img = x[:, 0]
    batch = np.arange(n)[:, None, None]

    def px(yy, xx):
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        return np.where(ok, img[batch, np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0)

    out = (px(y0, x0) * (1 - fx) * (1 - fy) + px(y0, x0 + 1) * fx * (1 - fy)
           + px(y0 + 1, x0) * (1 - fx) * fy + px(y0 + 1, x0 + 1) * fx * fy)
    return out[:, None].astype(np.float32)
