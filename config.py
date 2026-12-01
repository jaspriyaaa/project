"""Central configuration for LUXURA AI."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
PRODUCTS_CSV = DATA_DIR / "products.csv"

ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
BANNER_PATH = ASSETS_DIR / "banner.jpg"

MODELS_DIR = BASE_DIR / "models"
INDEX_PATH = MODELS_DIR / "feature_index.joblib"

APP_NAME = "LUXURA AI"
TAGLINE = "Fashion that finds you."
CURRENCY = "$"  # change to "₹", "€", ... if you like

# --- ML settings -----------------------------------------------------------
# Pretrained CNN used for image features: "resnet18" (fast) or "resnet50" (stronger, slower).
CNN_MODEL = "resnet18"
# Final feature vector = [CNN block * CNN_WEIGHT | colour block * COLOR_WEIGHT]; each block is L2-normalised.
CNN_WEIGHT = 1.0
COLOR_WEIGHT = 0.7
# Weights used when PyTorch / pretrained weights are unavailable (hand-crafted fallback).
FALLBACK_COLOR_WEIGHT = 0.7
FALLBACK_SHAPE_WEIGHT = 1.5

# --- Catalogue vocabulary --------------------------------------------------
CATEGORIES = [
    "Dresses", "Tops", "Shirts", "Jeans", "Trousers", "Jackets",
    "Shoes", "Bags", "Accessories", "Ethnic Wear",
]
GENDERS = ["Women", "Men"]  # products may also be "Unisex" (shown under both)

# Reference colours used to put a name on a dominant colour of an uploaded photo.
COLOR_NAMES = {
    "Black": (24, 24, 26), "Charcoal": (60, 62, 68), "Grey": (140, 140, 145),
    "White": (244, 244, 240), "Ivory": (240, 232, 215), "Beige": (214, 192, 160),
    "Tan": (190, 150, 100), "Brown": (110, 72, 48), "Navy": (30, 48, 96),
    "Blue": (50, 100, 190), "Sky Blue": (120, 170, 214), "Teal": (30, 130, 140),
    "Green": (40, 140, 70), "Emerald": (24, 122, 92), "Olive": (104, 112, 60),
    "Yellow": (232, 205, 60), "Mustard": (214, 164, 40), "Orange": (232, 132, 40),
    "Coral": (238, 110, 90), "Red": (190, 40, 45), "Burgundy": (122, 28, 52),
    "Pink": (232, 150, 175), "Rose": (214, 106, 130), "Purple": (110, 60, 150),
    "Lavender": (160, 140, 200), "Gold": (200, 160, 70), "Silver": (190, 192, 198),
}
