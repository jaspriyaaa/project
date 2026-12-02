"""Recommendation engine: content-based, image-upload, personalised and text search."""
from __future__ import annotations

import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from utils.data_loader import product_image_path
from utils.image_processing import FeatureExtractor, load_image, torch_available


def catalog_fingerprint(products: pd.DataFrame) -> str:
    """Hash of the catalogue file contents + image file sizes; changes => features must be rebuilt."""
    h = hashlib.md5()
    h.update(config.CNN_MODEL.encode())
    for _, row in products.iterrows():
        p = product_image_path(row)
        h.update(f"{row['product_id']}|{row['image']}|{p.stat().st_size if p else -1}".encode())
    return h.hexdigest()


class FashionRecommender:
    def __init__(self, products: pd.DataFrame, features: np.ndarray, backend: str, info: str = ""):
        self.products = products.reset_index(drop=True)
        self.features = features.astype(np.float32)
        self.backend = backend
        self.info = info
        self.extractor = FeatureExtractor(backend)
        self._id_to_idx = {pid: i for i, pid in enumerate(self.products["product_id"])}
        # TF-IDF search index (character n-grams => tolerant to typos and partial words)
        self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        self._tfidf_matrix = self._tfidf.fit_transform(self._search_text())

    # ------------------------------------------------------------------ helpers
    @property
    def backend_label(self) -> str:
        return {
            "resnet18": "ResNet18 (ImageNet-pretrained) + colour histogram",
            "resnet50": "ResNet50 (ImageNet-pretrained) + colour histogram",
            "handcrafted": "Hand-crafted colour + silhouette features (fallback mode)",
        }[self.backend]

    def _search_text(self) -> list[str]:
        p = self.products
        return (p["name"] + " " + p["category"] + " " + p["gender"] + " " + p["color"] + " "
                + p["brand"] + " " + p["tags"] + " " + p["description"]).tolist()

    def _gender_mask(self, gender: str | None) -> np.ndarray:
        if not gender or gender == "All":
            return np.ones(len(self.products), dtype=bool)
        return np.array(self.products["gender"].isin([gender, "Unisex"]), dtype=bool)

    def _rank(self, scores: np.ndarray, k: int, exclude=(), category=None, gender=None) -> pd.DataFrame:
        scores = scores.astype(float).copy()
        valid = self._gender_mask(gender)
        if category and category != "All":
            valid &= np.array(self.products["category"] == category, dtype=bool)
        for i in exclude:
            valid[i] = False
        scores[~valid] = -np.inf
        order = np.argsort(-scores)[:k]
        order = [i for i in order if np.isfinite(scores[i])]
        out = self.products.iloc[order].copy()
        out["score"] = [float(np.clip(scores[i], 0, 1)) for i in order]
        return out

    # ------------------------------------------------------------------ A. content-based
    def similar_products(self, product_id: str, k: int = 8, same_category: bool = False,
                         gender: str | None = None) -> pd.DataFrame:
        i = self._id_to_idx[str(product_id)]
        sims = cosine_similarity(self.features[i: i + 1], self.features)[0]
        category = self.products.loc[i, "category"] if same_category else None
        return self._rank(sims, k, exclude=[i], category=category, gender=gender)

    # ------------------------------------------------------------------ B. image-based
    def similar_to_image(self, image, k: int = 8, category: str | None = None,
                         gender: str | None = None) -> pd.DataFrame:
        img = image if hasattr(image, "convert") else load_image(image)
        q = self.extractor.extract(img)[None, :]
        sims = cosine_similarity(q, self.features)[0]
        return self._rank(sims, k, category=category, gender=gender)

    # ------------------------------------------------------------------ D. personalised
    def personalized(self, gender: str | None = None, categories=(), colors=(), price_range=None,
                     liked_ids=(), k: int = 8) -> pd.DataFrame:
        p = self.products
        n = len(p)
        liked_idx = [self._id_to_idx[x] for x in liked_ids if x in self._id_to_idx]

        # visual taste: similarity to the centroid of the liked items
        if liked_idx:
            centroid = self.features[liked_idx].mean(axis=0, keepdims=True)
            visual = np.clip(cosine_similarity(centroid, self.features)[0], 0, 1)
        else:
            visual = np.zeros(n)

        # attribute match (neutral 0.5 when the user expressed no preference)
        cat_score = np.array(p["category"].isin(categories), dtype=float) if categories else np.full(n, 0.5)
        col_score = np.array(p["color"].isin(colors), dtype=float) if colors else np.full(n, 0.5)
        attr = 0.6 * cat_score + 0.4 * col_score

        # price fit
        if price_range and p["price"].notna().any():
            lo, hi = price_range
            width = max(hi - lo, 1.0)
            price = p["price"].fillna((lo + hi) / 2).to_numpy()
            dist = np.where(price < lo, lo - price, np.where(price > hi, price - hi, 0.0))
            price_score = np.clip(1 - dist / width, 0, 1)
        else:
            price_score = np.full(n, 0.5)

        if liked_idx:
            total = 0.50 * visual + 0.35 * attr + 0.15 * price_score
        else:
            total = 0.70 * attr + 0.30 * price_score
        return self._rank(total, k, exclude=liked_idx, gender=gender)

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int = 50, category: str | None = None,
               gender: str | None = None) -> pd.DataFrame:
        query = (query or "").strip().lower()
        if not query:
            return self._rank(np.ones(len(self.products)), k, category=category, gender=gender)
        sims = cosine_similarity(self._tfidf.transform([query]), self._tfidf_matrix)[0]
        text = pd.Series(self._search_text()).str.lower()
        sims = sims + 0.5 * text.str.contains(query, regex=False).to_numpy()  # exact substring bonus
        out = self._rank(sims, k, category=category, gender=gender)
        return out[out["score"] > 0.12]

    # ------------------------------------------------------------------ evaluation
    def evaluate_precision_at_k(self, k: int = 5) -> dict:
        """Leave-one-out: how many of the top-k neighbours share the query item's category / colour."""
        sims = cosine_similarity(self.features)
        np.fill_diagonal(sims, -np.inf)
        top = np.argsort(-sims, axis=1)[:, :k]
        cats = self.products["category"].to_numpy()
        cols = self.products["color"].to_numpy()
        cat_p = float(np.mean([(cats[top[i]] == cats[i]).mean() for i in range(len(cats))]))
        col_p = float(np.mean([(cols[top[i]] == cols[i]).mean() for i in range(len(cats))]))
        return {"k": k, "category_precision": cat_p, "color_precision": col_p, "n_products": len(cats)}


# ---------------------------------------------------------------------- building / persistence
def build_features(products: pd.DataFrame, backend: str, progress=None) -> np.ndarray:
    extractor = FeatureExtractor(backend)
    feats, batch, batch_idx = [None] * len(products), [], []
    for i, row in products.iterrows():
        path = product_image_path(row)
        if path is None:
            continue
        batch.append(load_image(path))
        batch_idx.append(i)
        if len(batch) == 16:
            for j, f in zip(batch_idx, extractor.extract_many(batch)):
                feats[j] = f
            batch, batch_idx = [], []
            if progress:
                progress(i / len(products))
    if batch:
        for j, f in zip(batch_idx, extractor.extract_many(batch)):
            feats[j] = f
    dim = next((len(f) for f in feats if f is not None), None)
    if dim is None:
        raise RuntimeError("No product images could be read - check data/images/.")
    return np.vstack([f if f is not None else np.zeros(dim) for f in feats])


def load_or_build_recommender(products: pd.DataFrame, force_rebuild: bool = False,
                              progress=None) -> FashionRecommender:
    """Load the saved feature index if it matches the catalogue; otherwise (re)build it.

    Preference order: ResNet backend (config.CNN_MODEL) -> hand-crafted fallback.
    """
    fingerprint = catalog_fingerprint(products)
    saved = None
    if config.INDEX_PATH.exists() and not force_rebuild:
        try:
            saved = joblib.load(config.INDEX_PATH)
        except Exception:
            saved = None

    cnn_possible = torch_available()
    if saved and saved.get("fingerprint") == fingerprint and saved.get("product_ids") == products["product_id"].tolist():
        backend = saved["backend"]
        good_enough = (backend == config.CNN_MODEL) or not cnn_possible or saved.get("cnn_attempted", False)
        if good_enough:
            return FashionRecommender(products, saved["features"], backend, saved.get("info", ""))

    backend, info, attempted = "handcrafted", "", False
    features = None
    if cnn_possible:
        attempted = True
        try:
            features = build_features(products, config.CNN_MODEL, progress)
            backend = config.CNN_MODEL
        except Exception as exc:  # no internet for weights, corrupt cache, ...
            info = f"{config.CNN_MODEL} unavailable ({type(exc).__name__}: {exc}); using fallback features."
    else:
        info = "PyTorch is not installed; using fallback features."
    if features is None:
        features = build_features(products, "handcrafted", progress)

    try:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"fingerprint": fingerprint, "backend": backend, "features": features,
                     "product_ids": products["product_id"].tolist(), "cnn_attempted": attempted,
                     "info": info}, config.INDEX_PATH)
    except Exception:
        pass  # read-only folder: still usable in memory
    return FashionRecommender(products, features, backend, info)
