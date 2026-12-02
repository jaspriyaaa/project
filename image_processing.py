"""Image loading, colour analysis and feature extraction (ResNet CNN + colour histogram).

Two feature "backends" exist:

* ``resnet18`` / ``resnet50`` - pretrained ImageNet CNN (PyTorch/torchvision) embedding
  concatenated with a colour histogram block.  This is the main pipeline.
* ``handcrafted`` - colour histogram + silhouette descriptor.  Used only as a safety net when
  PyTorch or the pretrained weights cannot be loaded, so the website never crashes.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage
from sklearn.cluster import KMeans

import config

MAX_SIDE = 1024
HIST_BINS = 53  # 48 chromatic bins + 5 achromatic bins


# --------------------------------------------------------------------------- loading
def load_image(src) -> Image.Image:
    """Open a path / file-like object as an upright RGB image (transparency -> white)."""
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(canvas, rgba)
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


def placeholder_image(width: int = 800, height: int = 1000, text: str = "Image unavailable") -> Image.Image:
    """Neutral placeholder shown when a product image file is missing."""
    img = Image.new("RGB", (width, height), (238, 233, 226))
    d = ImageDraw.Draw(img)
    d.rectangle([width * 0.3, height * 0.36, width * 0.7, height * 0.60], outline=(184, 151, 90), width=6)
    try:
        font = ImageFont.load_default(size=max(18, width // 24))
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    box = d.textbbox((0, 0), text, font=font)
    d.text(((width - (box[2] - box[0])) / 2, height * 0.66), text, fill=(120, 110, 100), font=font)
    return img


# --------------------------------------------------------------------------- background / mask
def _row_background(arr: np.ndarray) -> np.ndarray:
    """Estimate the background colour of every row from the left/right image borders."""
    edge = np.concatenate([arr[:, :4], arr[:, -4:]], axis=1).astype(float)
    return np.median(edge, axis=1)  # (H, 3)


def border_color(img: Image.Image) -> tuple[int, int, int]:
    arr = np.asarray(img.convert("RGB"))
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return tuple(int(v) for v in np.median(border, axis=0))


def foreground_mask(arr: np.ndarray, threshold: float = 26.0) -> np.ndarray:
    """Rough garment/foreground mask: pixels that differ from the (row-wise) background."""
    bg = _row_background(arr)[:, None, :]
    diff = np.sqrt(((arr.astype(float) - bg) ** 2).sum(axis=2))
    mask = diff > threshold
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_fill_holes(mask)
    frac = mask.mean()
    if frac < 0.03 or frac > 0.97:  # plain-white item or cluttered photo: use everything
        mask = np.ones_like(mask, dtype=bool)
    return mask


# --------------------------------------------------------------------------- hand-crafted blocks
def color_histogram(arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Hellinger-normalised HSV histogram (unit L2 norm), measured on foreground pixels."""
    hsv = np.asarray(Image.fromarray(arr).convert("HSV")).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    chromatic = s >= 40
    chrom_bin = (h * 12 // 256) * 4 + (s >= 140).astype(int) * 2 + (v >= 130).astype(int)
    achrom_bin = 48 + np.minimum(v * 5 // 256, 4)
    bins = np.where(chromatic, chrom_bin, achrom_bin)
    sel = bins[mask] if mask is not None and mask.any() else bins.ravel()
    hist = np.bincount(sel, minlength=HIST_BINS).astype(float)
    hist /= max(hist.sum(), 1.0)
    return np.sqrt(hist)


def shape_descriptor(mask: np.ndarray, grid: int = 20) -> np.ndarray:
    """Position/scale-invariant silhouette: bounding box of the mask drawn into a grid x grid canvas."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros(grid * grid)
    crop = mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    scale = grid / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(crop).resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("L", (grid, grid), 0)
    canvas.paste(small, ((grid - new_w) // 2, (grid - new_h) // 2))
    vec = np.asarray(canvas, dtype=float).ravel() / 255.0
    return vec / (np.linalg.norm(vec) + 1e-9)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


# --------------------------------------------------------------------------- dominant colours
def nearest_color_name(rgb) -> str:
    rgb = np.array(rgb, dtype=float)
    return min(config.COLOR_NAMES, key=lambda n: float(((np.array(config.COLOR_NAMES[n]) - rgb) ** 2).sum()))


def dominant_colors(img: Image.Image, k: int = 4) -> list[tuple[tuple[int, int, int], float, str]]:
    """K-means dominant colours of the foreground: [(rgb, share, name), ...] sorted by share."""
    small = img.copy()
    small.thumbnail((160, 160))
    arr = np.asarray(small.convert("RGB"))
    pix = arr[foreground_mask(arr)].astype(float)
    if len(pix) < k:
        pix = arr.reshape(-1, 3).astype(float)
    if len(pix) > 4000:
        pix = pix[np.random.RandomState(0).choice(len(pix), 4000, replace=False)]
    k = min(k, len(np.unique(pix, axis=0)))
    km = KMeans(n_clusters=max(k, 1), n_init=3, random_state=0).fit(pix)
    counts = np.bincount(km.labels_, minlength=len(km.cluster_centers_)) / len(pix)
    out = []
    for i in np.argsort(-counts):
        rgb = tuple(int(c) for c in km.cluster_centers_[i])
        out.append((rgb, float(counts[i]), nearest_color_name(rgb)))
    return out


# --------------------------------------------------------------------------- extractor
def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except Exception:
        return False


class FeatureExtractor:
    """Turns a PIL image into a unit-length feature vector.  ``backend`` selects the pipeline."""

    def __init__(self, backend: str = "handcrafted"):
        if backend not in ("handcrafted", "resnet18", "resnet50"):
            raise ValueError(f"Unknown backend: {backend}")
        self.backend = backend
        self._model = None
        self._transform = None

    # -- CNN ---------------------------------------------------------------
    def _load_cnn(self):
        import torch
        from torchvision import models, transforms

        if self.backend == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = torch.nn.Identity()  # keep the global-average-pooled embedding (512-d / 2048-d)
        model.eval()
        self._model = model
        self._transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _cnn_embeddings(self, imgs: list[Image.Image]) -> np.ndarray:
        import torch

        if self._model is None:
            self._load_cnn()
        tensors = []
        for img in imgs:
            padded = ImageOps.pad(img, (224, 224), color=border_color(img), method=Image.LANCZOS)
            tensors.append(self._transform(padded))
        out = []
        with torch.no_grad():
            for i in range(0, len(tensors), 16):
                batch = torch.stack(tensors[i: i + 16])
                out.append(self._model(batch).cpu().numpy())
        return np.vstack(out)

    # -- public ------------------------------------------------------------
    def _handcrafted_blocks(self, img: Image.Image):
        small = img.copy()
        small.thumbnail((256, 256))
        arr = np.asarray(small.convert("RGB"))
        mask = foreground_mask(arr)
        return color_histogram(arr, mask), shape_descriptor(mask)

    def extract_many(self, imgs: list[Image.Image]) -> np.ndarray:
        blocks = [self._handcrafted_blocks(im) for im in imgs]
        colors = np.vstack([b[0] for b in blocks])
        if self.backend == "handcrafted":
            shapes = np.vstack([b[1] for b in blocks])
            feats = np.hstack([colors * config.FALLBACK_COLOR_WEIGHT, shapes * config.FALLBACK_SHAPE_WEIGHT])
        else:
            cnn = self._cnn_embeddings(imgs)
            cnn = cnn / (np.linalg.norm(cnn, axis=1, keepdims=True) + 1e-9)
            feats = np.hstack([cnn * config.CNN_WEIGHT, colors * config.COLOR_WEIGHT])
        return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)

    def extract(self, img: Image.Image) -> np.ndarray:
        return self.extract_many([img])[0]
