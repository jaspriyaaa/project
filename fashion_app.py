"""LUXURA AI - Streamlit user interface (all pages).  Launched through app.py."""
from __future__ import annotations

import base64
import html

import pandas as pd
import streamlit as st

import config
from utils.data_loader import format_price, load_products, product_image_path
from utils.image_processing import dominant_colors, load_image, placeholder_image
from utils.recommender import load_or_build_recommender

PAGES = ["Home", "Explore Fashion", "AI Recommendations", "Upload an Image", "About LUXURA AI"]
PAGE_SIZE = 12

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', 'Segoe UI', sans-serif; }
h1, h2, h3, .serif { font-family: 'Playfair Display', Georgia, serif !important; letter-spacing: .2px; color:#1B1B1F; }
.block-container { padding-top: 1.4rem; max-width: 1240px; }
header[data-testid="stHeader"] { background: transparent; }
.hero { border-radius: 18px; padding: 64px 48px; color: #fff; background-size: cover; background-position: center;
        box-shadow: 0 14px 40px rgba(60,20,30,.25); margin-bottom: 1.4rem; }
.hero h1 { color:#fff !important; font-size: clamp(2rem, 5vw, 3.6rem); margin:0 0 .4rem 0; line-height:1.1; }
.hero p { font-size: clamp(1rem, 2vw, 1.2rem); max-width: 560px; color:#f1e6d3; margin-bottom:0; }
.hero .eyebrow { letter-spacing: 4px; font-size: .8rem; color: #e3c88f; text-transform: uppercase; margin-bottom:.8rem; }
.section-title { font-family:'Playfair Display',serif; font-size:1.7rem; margin: 1.6rem 0 .2rem 0; color:#1B1B1F; }
.section-sub { color:#7a7068; margin-bottom: .8rem; }
.gold-rule { width:56px; height:3px; background:#B8975A; border-radius:2px; margin:.1rem 0 .9rem 0; }
.brand { font-size:.72rem; letter-spacing:2px; text-transform:uppercase; color:#B8975A; font-weight:600; margin-top:.35rem; }
.pname { font-family:'Playfair Display',serif; font-size:1.02rem; font-weight:600; color:#1B1B1F; line-height:1.25; min-height:2.5em; }
.pmeta { font-size:.82rem; color:#7a7068; }
.price { font-weight:600; color:#5B1A2B; font-size:1.02rem; }
.chip { display:inline-block; padding:2px 10px; border-radius:99px; background:#F1EBE1; color:#5B1A2B; font-size:.75rem; margin:0 4px 4px 0; }
.swatch { display:inline-block; width:34px; height:34px; border-radius:50%; border:2px solid #fff; box-shadow:0 0 0 1px #ddd; margin-right:6px; vertical-align:middle; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:14px; background:#fff; }
div[data-testid="stImage"] img { border-radius: 10px; }
.stButton > button { border-radius: 99px; border: 1px solid #B8975A; color:#5B1A2B; background:#fff; font-weight:600; }
.stButton > button:hover { background:#B8975A; color:#fff; border-color:#B8975A; }
.footer { text-align:center; color:#9a9088; font-size:.8rem; margin-top:3rem; padding:1.2rem 0; border-top:1px solid #e6dfd3; }
@media (max-width: 640px) { .hero { padding: 36px 22px; } }
</style>
"""


# ----------------------------------------------------------------------------- state & helpers
def go(page: str, **state):
    """Button callback: switch page and optionally pre-set widget values."""
    st.session_state["page"] = page
    for key, value in state.items():
        st.session_state[key] = value


@st.cache_data(show_spinner=False)
def _b64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


@st.cache_resource(show_spinner="Preparing the AI engine (first run extracts image features)...")
def get_system():
    products, error = load_products()
    if error:
        return None, None, error
    try:
        recommender = load_or_build_recommender(products)
    except Exception as exc:
        return products, None, f"Could not build the recommendation index: {exc}"
    return products, recommender, None


def show_image(row):
    path = product_image_path(row)
    if path is not None:
        st.image(str(path), use_container_width=True)
    else:
        st.image(placeholder_image(), use_container_width=True)


def product_card(row, ctx: str, score: float | None = None):
    pid = row["product_id"]
    with st.container(border=True):
        show_image(row)
        st.markdown(
            f"<div class='brand'>{html.escape(row['brand'] or config.APP_NAME)}</div>"
            f"<div class='pname'>{html.escape(row['name'])}</div>"
            f"<div class='pmeta'>{html.escape(row['category'])} · {html.escape(row['gender'])}"
            f" · <span class='price'>{format_price(row['price'])}</span></div>",
            unsafe_allow_html=True,
        )
        if score is not None:
            st.progress(float(min(max(score, 0.0), 1.0)))
            st.caption(f"Match score: {score * 100:.0f}%")
        st.button("Find similar", key=f"sim_{ctx}_{pid}", use_container_width=True, on_click=go,
                  args=("AI Recommendations",), kwargs={"selected_product": pid})
        with st.expander("Details"):
            st.write(row["description"] or "No description available.")
            st.markdown(
                "".join(f"<span class='chip'>{html.escape(str(x))}</span>"
                        for x in [row["color"], row["category"], row["gender"]] if x),
                unsafe_allow_html=True)


def product_grid(df: pd.DataFrame, ctx: str, cols: int = 4, show_score: bool = False):
    if df.empty:
        st.info("No products match your filters. Try a different search or clear a filter.")
        return
    rows = list(df.itertuples(index=False))
    columns_names = list(df.columns)
    for start in range(0, len(rows), cols):
        columns = st.columns(cols)
        for col, tup in zip(columns, rows[start: start + cols]):
            row = dict(zip(columns_names, tup))
            with col:
                product_card(row, ctx, row.get("score") if show_score else None)


def section(title: str, subtitle: str = ""):
    st.markdown(f"<div class='section-title'>{html.escape(title)}</div><div class='gold-rule'></div>"
                + (f"<div class='section-sub'>{html.escape(subtitle)}</div>" if subtitle else ""),
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------- pages
def page_home(products, rec):
    banner = f"url(data:image/jpeg;base64,{_b64(str(config.BANNER_PATH))})" if config.BANNER_PATH.exists() \
        else "linear-gradient(120deg,#3c1220,#1b1b1f)"
    st.markdown(
        f"<div class='hero' style=\"background-image: linear-gradient(90deg, rgba(30,10,18,.78) 0%, rgba(30,10,18,.25) 70%), {banner}\">"
        f"<div class='eyebrow'>AI Fashion Stylist</div><h1>{config.TAGLINE}</h1>"
        f"<p>Discover looks you will love. Search the collection, pick what you like, or upload a photo and let "
        f"our neural network find visually similar pieces.</p></div>", unsafe_allow_html=True)

    query = st.text_input("Search", key="home_query", placeholder="Try: red evening dress, leather tote, denim jeans...",
                          label_visibility="collapsed")
    if query:
        section(f"Results for \"{query}\"")
        product_grid(rec.search(query, k=8), "home_search")
        st.divider()

    section("Explore Fashion Categories", "Jump straight into a collection")
    # One tile per product category (all 10 from config.CATEGORIES), laid out as 2 rows of 5.
    tiles = [(c, "explore_category", c) for c in config.CATEGORIES]
    for start in range(0, len(tiles), 5):
        cols = st.columns(5)
        for col, (label, key, value) in zip(cols, tiles[start: start + 5]):
            subset = products[products[key.replace("explore_", "")] == value]
            if subset.empty:
                continue
            with col, st.container(border=True):
                show_image(subset.iloc[0])
                reset = {"explore_gender": "All", "explore_category": "All", "explore_query": ""}
                reset[key] = value
                st.button(label, key=f"tile_{label}", use_container_width=True, on_click=go,
                          args=("Explore Fashion",), kwargs=reset)

    section("Featured Products", "Hand-picked highlights from the collection")
    featured = products.sort_values(["popularity"], ascending=False).groupby("category").head(1).head(4)
    product_grid(featured, "featured")

    section("Trending Fashion", "Most popular pieces right now (demo popularity scores)")
    trending = products.sort_values("popularity", ascending=False).head(8)
    product_grid(trending, "trending")


def page_explore(products, rec):
    section("Explore Fashion", "Browse the full collection - filter, search and open product details")
    c1, c2, c3, c4 = st.columns([3, 1.4, 1.4, 1.6])
    query = c1.text_input("Search products", key="explore_query", placeholder="Search by name, colour, style...")
    category = c2.selectbox("Category", ["All"] + sorted(products["category"].unique().tolist()), key="explore_category")
    gender = c3.selectbox("For", ["All", "Women", "Men"], key="explore_gender")
    sort = c4.selectbox("Sort by", ["Relevance", "Price: low to high", "Price: high to low", "Name A-Z", "Trending"],
                        key="explore_sort")

    result = rec.search(query, k=len(products), category=category, gender=gender)
    if sort == "Price: low to high":
        result = result.sort_values("price")
    elif sort == "Price: high to low":
        result = result.sort_values("price", ascending=False)
    elif sort == "Name A-Z":
        result = result.sort_values("name")
    elif sort == "Trending":
        result = result.sort_values("popularity", ascending=False)

    limit_key = f"explore_limit::{query}|{category}|{gender}|{sort}"
    limit = st.session_state.get(limit_key, PAGE_SIZE)
    st.caption(f"{len(result)} product(s) found")
    product_grid(result.head(limit), "explore")
    if len(result) > limit:
        st.button("Load more", key="load_more", on_click=lambda: st.session_state.update({limit_key: limit + PAGE_SIZE}))


def _label(products):
    return {r.product_id: f"{r.name}  ({r.category})" for r in products.itertuples()}


def page_recommendations(products, rec):
    section("AI Recommendations", "Content-based similarity and personalised picks powered by image features")
    tab1, tab2 = st.tabs(["Similar to a product", "Personalised for you"])

    with tab1:
        labels = _label(products)
        ids = list(labels)
        if st.session_state.get("selected_product") not in ids:
            st.session_state["selected_product"] = ids[0]
        pid = st.selectbox("Choose a product you like", ids, format_func=labels.get, key="selected_product")
        c1, c2, c3 = st.columns(3)
        k = c1.slider("How many recommendations", 4, 16, 8, 4, key="rec_k")
        same_cat = c2.checkbox("Same category only", key="rec_same_cat")
        gender = c3.selectbox("Show items for", ["All", "Women", "Men"], key="rec_gender")

        item = products[products["product_id"] == pid].iloc[0]
        left, right = st.columns([1, 2])
        with left:
            show_image(item)
        with right:
            st.markdown(f"<div class='brand'>{html.escape(item['brand'])}</div>"
                        f"<h3 style='margin-top:0'>{html.escape(item['name'])}</h3>"
                        f"<div class='price'>{format_price(item['price'])}</div>", unsafe_allow_html=True)
            st.write(item["description"])
            st.markdown("".join(f"<span class='chip'>{html.escape(x)}</span>"
                                for x in [item["category"], item["gender"], item["color"]] if x),
                        unsafe_allow_html=True)
            st.caption(f"Similarity is computed with cosine similarity on: {rec.backend_label}.")
        st.markdown("#### Visually similar products")
        recs = rec.similar_products(pid, k=k, same_category=same_cat, gender=gender)
        product_grid(recs, "simrec", show_score=True)

    with tab2:
        st.write("Tell us what you like. Add products you love and LUXURA AI blends their visual style "
                 "with your preferences.")
        c1, c2 = st.columns(2)
        gender = c1.radio("I shop for", ["Any", "Women", "Men"], horizontal=True, key="pers_gender")
        cats = c2.multiselect("Favourite categories", sorted(products["category"].unique()), key="pers_cats")
        c3, c4 = st.columns(2)
        colors = c3.multiselect("Favourite colours", sorted(c for c in products["color"].unique() if c), key="pers_colors")
        if products["price"].notna().any():
            lo, hi = float(products["price"].min()), float(products["price"].max())
            price_range = c4.slider("Budget", lo, hi, (lo, hi), key="pers_price")
        else:
            price_range = None
        liked = st.multiselect("Products you already like (optional)", ids, format_func=labels.get, key="pers_liked")
        k2 = st.slider("Number of picks", 4, 16, 8, 4, key="pers_k")
        picks = rec.personalized(None if gender == "Any" else gender, cats, colors, price_range, liked, k2)
        st.markdown("#### Your picks")
        product_grid(picks, "pers", show_score=True)


def page_upload(products, rec):
    section("Upload an Image", "Upload a photo of clothing - we analyse it and find visually similar products")
    upload = st.file_uploader("Choose a clothing image (JPG, PNG or WEBP)", type=["jpg", "jpeg", "png", "webp"])
    c1, c2, c3 = st.columns(3)
    k = c1.slider("Results", 4, 16, 8, 4, key="up_k")
    category = c2.selectbox("Limit to category", ["All"] + sorted(products["category"].unique().tolist()), key="up_cat")
    gender = c3.selectbox("Show items for", ["All", "Women", "Men"], key="up_gender")
    if upload is None:
        st.info("Tip: photos of a single garment on a plain background work best.")
        return
    try:
        img = load_image(upload)
    except Exception:
        st.error("That file could not be read as an image. Please upload a valid JPG, PNG or WEBP file.")
        return

    left, right = st.columns([1, 2])
    with left:
        st.image(img, caption="Your image", use_container_width=True)
    with right:
        st.markdown("#### What the AI sees")
        try:
            palette = dominant_colors(img, k=4)
            st.markdown("".join(
                f"<span class='swatch' style='background:rgb{rgb}' title='{name}'></span>"
                f"<span class='pmeta' style='margin-right:14px'>{name} {share * 100:.0f}%</span>"
                for rgb, share, name in palette), unsafe_allow_html=True)
        except Exception:
            st.caption("Colour analysis unavailable for this image.")
        st.caption(f"Feature engine: {rec.backend_label}")
        if rec.info:
            st.warning(rec.info)
    try:
        with st.spinner("Finding similar products..."):
            recs = rec.similar_to_image(img, k=k, category=category, gender=gender)
    except Exception as exc:
        st.error(f"Could not analyse the image with the {rec.backend} model: {exc}")
        return
    st.markdown("#### Visually similar products")
    product_grid(recs, "upload", show_score=True)


def page_about(products, rec):
    section("About LUXURA AI")
    st.write(
        "LUXURA AI is an AI/ML fashion recommendation system built as a college project. It helps shoppers "
        "discover products using what the clothes *look like*, not just keywords.")
    st.markdown("#### How the AI works")
    st.markdown(
        "1. **Feature extraction** - every product image is passed through a pretrained convolutional neural "
        "network (ResNet, trained on ImageNet) with its classifier removed. The output is an embedding vector that "
        "describes shape, texture and style.\n"
        "2. **Colour features** - an HSV colour histogram of the garment (background removed) is added, because "
        "CNN embeddings alone are partly colour-blind.\n"
        "3. **Similarity search** - vectors are L2-normalised and compared with *cosine similarity* "
        "(scikit-learn). The closest products are recommended and the score is shown as a match percentage.\n"
        "4. **Image upload** - your photo goes through the same pipeline, so it lands in the same feature space "
        "as the catalogue.\n"
        "5. **Personalisation** - picks combine visual similarity to products you like with your category, colour "
        "and budget preferences.\n"
        "6. **Search** - text search uses TF-IDF character n-grams, so partial words and typos still match.")
    st.markdown("#### System status")
    m = rec.evaluate_precision_at_k(5)
    c1, c2, c3 = st.columns(3)
    c1.metric("Products indexed", m["n_products"])
    c2.metric("Same-category precision@5", f"{m['category_precision'] * 100:.0f}%")
    c3.metric("Same-colour precision@5", f"{m['color_precision'] * 100:.0f}%")
    st.caption(f"Feature engine in use: {rec.backend_label}. Precision is measured leave-one-out on the catalogue: "
               "for each product, how many of its 5 nearest neighbours share its category / colour.")
    st.markdown("#### Tech stack")
    st.markdown("Python · Streamlit · PyTorch & Torchvision (ResNet) · scikit-learn · NumPy · Pandas · Pillow · Joblib")
    st.caption("Demo note: the bundled catalogue uses generated studio-style illustrations and demo prices / popularity "
               "scores. See README.md to plug in a real photographic dataset.")


# ----------------------------------------------------------------------------- main
def main():
    st.set_page_config(page_title=f"{config.APP_NAME} - Fashion Recommender", page_icon="👗", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    products, rec, error = get_system()
    with st.sidebar:
        if config.LOGO_PATH.exists():
            st.image(str(config.LOGO_PATH), use_container_width=True)
        else:
            st.markdown(f"## {config.APP_NAME}")
        if rec is not None:
            st.caption(f"{len(products)} products · {rec.backend_label}")
        st.caption("Use the menu at the top of the page to navigate.")

    if error:
        st.error("LUXURA AI could not load its product data.")
        st.code(error)
        st.stop()

    if "page" not in st.session_state:
        st.session_state["page"] = PAGES[0]
    st.radio("Navigation", PAGES, key="page", horizontal=True, label_visibility="collapsed")

    pages = {"Home": page_home, "Explore Fashion": page_explore, "AI Recommendations": page_recommendations,
             "Upload an Image": page_upload, "About LUXURA AI": page_about}
    pages[st.session_state["page"]](products, rec)

    st.markdown(f"<div class='footer'>© {config.APP_NAME} · College AI/ML project · "
                f"Recommendations are computed by a neural-network feature pipeline.</div>", unsafe_allow_html=True)
