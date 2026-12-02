"""Loading and validating the product catalogue (framework-independent, no Streamlit here)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import config

REQUIRED_COLUMNS = ["product_id", "name", "category", "gender", "image"]
TEXT_COLUMNS = ["brand", "color", "tags", "description"]

MISSING_DATASET_HELP = (
    "The product catalogue was not found. Create the bundled demo catalogue with:\n\n"
    "    python tools/generate_catalog.py\n\n"
    "or import a real dataset (see README.md, section 'Using a real dataset')."
)


def load_products(csv_path: Path = config.PRODUCTS_CSV):
    """Return ``(DataFrame, None)`` on success or ``(None, error_message)`` - never raises."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None, MISSING_DATASET_HELP
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:  # corrupt / unreadable file
        return None, f"Could not read {csv_path.name}: {exc}"

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, f"{csv_path.name} is missing required column(s): {', '.join(missing)}"
    if df.empty:
        return None, f"{csv_path.name} contains no products."

    df["product_id"] = df["product_id"].astype(str)
    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("").astype(str) if col in df.columns else ""
    df["price"] = pd.to_numeric(df["price"], errors="coerce") if "price" in df.columns else float("nan")
    df["popularity"] = (
        pd.to_numeric(df["popularity"], errors="coerce").fillna(0) if "popularity" in df.columns else 0.0
    )
    df = df.drop_duplicates("product_id").reset_index(drop=True)
    return df, None


def product_image_path(row) -> Path | None:
    """Absolute path of a product's image, or ``None`` if the file is missing."""
    p = config.IMAGE_DIR / str(row["image"])
    return p if p.is_file() else None


def format_price(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{config.CURRENCY}{value:,.0f}"
