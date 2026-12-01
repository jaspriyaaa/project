# LUXURA AI - AI/ML Fashion Recommendation System

Streamlit website with **real** machine-learning recommendations: a pretrained **ResNet** CNN extracts image
features, and **cosine similarity** (scikit-learn) finds visually similar products. Upload your own clothing photo and
get matching products back.

Pages: **Home** (hero, search, categories, featured, trending) · **Explore Fashion** (grid, filters, search, details) ·
**AI Recommendations** (similar products with match scores + personalised picks) · **Upload an Image** · **About**.

---
## 1. Read this first (honest notes)

* **Product images.** The bundled catalogue is 72 *studio-style illustrations* drawn by `tools/generate_catalog.py`
  at 800x1000 and anti-aliased. They are razor sharp, never stretched, stored locally and cannot break - but they are
  **illustrations, not photographs**. For genuine photography use section 7 (real dataset).
* **Prices, brands, "trending"** in the demo catalogue are made-up demo values.
* **First launch** downloads the ResNet18 weights (~45 MB) from the internet once, then builds a feature index
  (about a minute on CPU). If the download is impossible, the app automatically falls back to hand-crafted colour +
  silhouette features and tells you so on screen (the *About* page and sidebar show which engine is active).
* Python 3.13 compatibility: `requirements.txt` lists minimum versions that publish Python 3.13 wheels
  (Streamlit 1.41+, NumPy 2.1+, pandas 2.2.3+, scikit-learn 1.5.2+, Pillow 11+, PyTorch 2.6+). PyTorch has supported
  3.13 since 2.5. If `pip install` still fails, see Troubleshooting.

---
## 2. Folder structure
```
LUXURA-AI/
├── app.py                  # entry point:  python -m streamlit run app.py
├── fashion_app.py          # all pages / UI
├── config.py               # paths, model choice, weights, categories
├── requirements.txt
├── .streamlit/config.toml  # theme
├── utils/
│   ├── data_loader.py      # reads products.csv safely
│   ├── image_processing.py # image loading, colour analysis, ResNet feature extractor
│   └── recommender.py      # similarity, personalisation, search, index save/load, evaluation
├── tools/
│   ├── generate_catalog.py       # (re)creates demo images, products.csv, logo, banner
│   ├── build_index.py            # pre-computes models/feature_index.joblib
│   └── import_kaggle_dataset.py  # use a real photographic dataset
├── data/products.csv, data/images/
├── assets/logo.png, assets/banner.jpg
├── models/feature_index.joblib   # saved features (auto-rebuilt when the catalogue changes)
└── notebooks/model_training.ipynb
```

---
## 3. Open in VS Code (Windows)
1. Install VS Code and the **Python** extension. Unzip the project, then **File -> Open Folder...** -> `LUXURA-AI`.
2. Open the terminal: **Terminal -> New Terminal** (PowerShell).

## 4. Install (PowerShell)
```powershell
cd path\to\LUXURA-AI
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If activation is blocked ("running scripts is disabled"):
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```
In VS Code press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `.venv`.

## 5. Run
```powershell
python -m streamlit run app.py
```
The browser opens at http://localhost:8501. Optional: pre-build the index (and see the evaluation) first with
`python tools/build_index.py --force`.

## 6. How the ML works
1. Each product image -> ResNet18 (ImageNet weights, classifier removed) -> 512-d embedding.
2. A colour block (HSV histogram of the garment, background removed) is appended, because CNN embeddings are partly
   colour-blind. Both blocks are L2-normalised and weighted (`CNN_WEIGHT`, `COLOR_WEIGHT` in `config.py`).
3. `cosine_similarity` ranks the catalogue for a chosen product (**content-based**) or for an uploaded photo
   (**image-based**).
4. **Personalised** picks = 50% visual similarity to products you like + 35% category/colour match + 15% budget fit.
5. Search = TF-IDF over character n-grams (tolerates typos). Switch to `resnet50` in `config.py` for a stronger model.

For best upload results use a single garment on a plain background.

## 7. Using a real dataset (real photographs)
1. Download **Fashion Product Images Dataset** (`paramaggarwal/fashion-product-images-dataset`) from Kaggle and unzip.
   *Do not use the "small" version - its images are only 60x80 px and will look blurry.*
2. Expected layout: `<folder>\styles.csv` and `<folder>\images\*.jpg`.
3. Import a balanced sample (default 40 per category, only images at least 400 px wide):
```powershell
python tools\import_kaggle_dataset.py --source "C:\data\fashion-dataset" --per-category 40
python -m streamlit run app.py
```
To restore the demo: `python tools\generate_catalog.py`.
To use your own images: put them in `data/images/` and list them in `data/products.csv`
(required columns: `product_id,name,category,gender,image`; optional: `brand,color,price,tags,description,popularity`),
then delete `models/feature_index.joblib`.
If `products.csv` is missing the app shows a help message instead of crashing.

## 8. Troubleshooting
| Problem | Fix |
|---|---|
| `streamlit` not recognised | `python -m streamlit run app.py` (with the venv active) |
| `pip install torch` fails on 3.13 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`; or create the venv with Python 3.12 (`py -3.12 -m venv .venv`) |
| Sidebar says "fallback mode" | PyTorch or the weights could not load (no internet?). Fix the cause, then `python tools/build_index.py --force` |
| `ModuleNotFoundError: config / utils` | Run from the project folder: `python -m streamlit run app.py` |
| Port busy | `python -m streamlit run app.py --server.port 8502` |
| Images missing / grey placeholder | Run `python tools/generate_catalog.py` |
| Results look stale after changing images | Delete `models/feature_index.joblib` |
| Upload gives poor matches | Use a clear photo of one item on a plain background |
