import base64
import html
import io
import pickle
import random
import time
import zipfile
import shutil

from huggingface_hub import hf_hub_download
from pathlib import Path
from st_keyup import st_keyup

import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image


# ==========================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# ==========================================

st.set_page_config(
    page_title="Fashion Recommendation System",
    page_icon="👗",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
STYLES_PATH = BASE_DIR / "styles.csv"

# Hugging Face Repository
HF_REPO_ID = "mustafa-can-s-tech/fashion-recommendation-system-resnet50"
DATA_DIR = BASE_DIR / "model_data"
DATA_DIR.mkdir(exist_ok=True)


@st.cache_resource
def ensure_images_folder():

    image_dir = BASE_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    # Daha önce bütün görseller çıkartılmışsa tekrar indirme
    existing_count = sum(
        1 for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".jpg"
    )

    if existing_count >= 44441:
        return image_dir

    st.info("Downloading and extracting product images...")

    # Hugging Face ZIP dosyasını indir
    zip_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="images.zip",
        repo_type="model"
    )

    extracted_count = 0

    with zipfile.ZipFile(zip_path, "r") as zip_ref:

        # ZIP içerisindeki JPG dosyalarını bul
        image_members = [
            info for info in zip_ref.infolist()
            if not info.is_dir()
            and info.filename.replace("\\", "/").lower().endswith(".jpg")
        ]

        if not image_members:
            raise ValueError(
                f"No JPG images found in ZIP. "
                f"First files: {zip_ref.namelist()[:10]}"
            )

        for info in image_members:

            # Windows yol ayırıcılarını Linux formatına dönüştür
            normalized_path = info.filename.replace("\\", "/")

            # Dosya adını al, klasör yapısını kullanma
            filename = normalized_path.rsplit("/", 1)[-1]

            if not filename:
                continue

            target_path = image_dir / filename

            # Görseli doğrudan images klasörüne çıkart
            with zip_ref.open(info) as source:
                with open(target_path, "wb") as destination:
                    shutil.copyfileobj(source, destination)

            extracted_count += 1

    # Sonucu kontrol et
    final_count = sum(
        1 for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".jpg"
    )

    print("Extracted images:", extracted_count)
    print("Total images:", final_count)

    if final_count < 44441:
        raise FileNotFoundError(
            f"Expected 44441 images, but found {final_count}."
        )

    return image_dir

TOP_N = 5           # Number of recommendations
PAGE_SIZE = 10      # Thumbnails per gallery page (2 rows x 5)
ALL = "All"
PANEL_HEIGHT = 730  # Same height for both top panels (pixels)
SKELETON_SECONDS = 0.8  # Minimum time the loading skeleton stays visible

FILTER_KEYS = ["age_group", "gender", "category", "article_type"]

# Age group -> gender values used in styles.csv
AGE_GROUPS = {
    "Adults": ["Men", "Women", "Unisex"],
    "Kids": ["Boys", "Girls"],
}

CATEGORY_LABELS = {
    "Topwear": "👕 Topwear",
    "Bottomwear": "👖 Bottomwear",
    "Dress": "👗 Dress / One-Piece",
    "Footwear": "👟 Footwear",
    "Accessories": "👜 Accessories",
}

# Apparel items whose subCategory is not Topwear, Bottomwear or Dress
APPAREL_TYPES = {
    "Topwear": ["Bra", "Camisoles", "Innerwear Vests", "Lounge Tshirts"],
    "Bottomwear": [
        "Boxers", "Briefs", "Trunk", "Lounge Pants", "Lounge Shorts",
        "Shapewear Bottoms", "Stockings", "Tights"
    ],
    "Dress": ["Baby Dolls", "Jumpsuit", "Nightdress", "Rompers", "Sarees"],
}


# ==========================================
# 2. CUSTOM STYLE (CSS)
# ==========================================

CUSTOM_CSS = """
<style>
.block-container {
    max-width: 1200px;
    padding-top: 3.5rem;
    padding-bottom: 2rem;
}
.hero {
    background: linear-gradient(120deg, #4f46e5 0%, #9333ea 50%, #db2777 100%);
    border-radius: 24px;
    padding: 40px;
    margin-bottom: 28px;
    color: #ffffff;
    box-shadow: 0 18px 40px rgba(147, 51, 234, 0.25);
}
.hero h1 {
    color: #ffffff;
    font-size: clamp(1.8rem, 4vw, 2.8rem);
    font-weight: 800;
    margin: 12px 0 8px 0;
    padding: 0;
}
.hero p { font-size: 1.05rem; opacity: 0.92; margin: 0; }
.badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.35);
    border-radius: 999px;
    padding: 4px 14px;
    margin: 0 8px 6px 0;
    font-size: 0.8rem;
    font-weight: 600;
}
.section-title { font-size: 1.35rem; font-weight: 700; margin: 8px 0 14px 0; }
.card {
    background: rgba(128, 128, 128, 0.07);
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 18px;
    padding: 12px;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.card:hover {
    transform: translateY(-6px);
    border-color: #9333ea;
    box-shadow: 0 14px 30px rgba(147, 51, 234, 0.22);
}
.card img, .card .missing {
    width: 100%;
    aspect-ratio: 3 / 4;
    object-fit: contain;
    background: #ffffff;
    border-radius: 12px;
}
.card .missing {
    display: flex;
    align-items: center;
    justify-content: center;
    color: #b91c1c;
    text-align: center;
    padding: 12px;
}
.card-name {
    margin-top: 10px;
    font-weight: 700;
    font-size: 0.92rem;
    line-height: 1.35;
    min-height: 2.7em;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.card { display: flex; flex-direction: column; }
.pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-top: 10px;
}
.pill, .rank {
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 0.74rem;
    font-weight: 600;
    line-height: 1.4;
}
.pill {
    background: #374151;
    color: #f9fafb;
    border: 1px solid #6b7280;
}
.rank {
    background: linear-gradient(120deg, #4f46e5, #db2777);
    color: #ffffff;
}
.product-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 18px;
}
@media (max-width: 900px) {
    .product-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.st-key-find_button, .st-key-find_button div, .st-key-find_button button {
    width: 100% !important;
}
.st-key-find_button button {
    background: linear-gradient(120deg, #4f46e5, #9333ea, #db2777);
    color: #ffffff;
    border: none;
    border-radius: 14px;
    padding: 0.8rem 1rem;
    font-weight: 700;
}
.st-key-find_button button:hover,
.st-key-find_button button:focus:not(:active) {
    color: #ffffff;
    box-shadow: 0 10px 24px rgba(147, 51, 234, 0.4);
}
/* Equal height top panels */
.st-key-selected_panel .card {
    background: transparent;
    border: none;
    padding: 0;
    box-shadow: none;
    transform: none;
}
.st-key-selected_panel .card img,
.st-key-selected_panel .card .missing {
    height: 460px;
    aspect-ratio: auto;
}

/* Clickable thumbnail gallery */
.st-key-gallery {
    display: grid !important;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px !important;
    align-content: start;
}
.st-key-gallery > div { width: 100% !important; min-width: 0; }
[class*="st-key-thumb_"], [class*="st-key-picked_"] {
    position: relative;
    gap: 0 !important;
}
.thumb {
    border: 2px solid rgba(128, 128, 128, 0.22);
    border-radius: 14px;
    padding: 5px;
    text-align: center;
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.thumb img, .thumb .missing {
    width: 100%;
    aspect-ratio: 3 / 4;
    object-fit: contain;
    background: #ffffff;
    border-radius: 9px;
}
.thumb .missing {
    display: flex;
    align-items: center;
    justify-content: center;
    color: #b91c1c;
    font-size: 0.75rem;
}
.thumb span { display: block; font-size: 0.74rem; font-weight: 600; }
[class*="st-key-thumb_"]:hover .thumb {
    border-color: #9333ea;
    transform: translateY(-3px);
}
[class*="st-key-picked_"] .thumb {
    border-color: #db2777;
    box-shadow: 0 0 0 3px rgba(219, 39, 119, 0.25);
}
[class*="st-key-thumb_"]:has(button:focus-visible) .thumb {
    outline: 3px solid #4f46e5;
}
/* Invisible button that covers the whole thumbnail */
[class*="st-key-pick_"] {
    position: absolute !important;
    inset: 0;
    z-index: 2;
    opacity: 0;
}
[class*="st-key-pick_"], [class*="st-key-pick_"] div,
[class*="st-key-pick_"] button {
    width: 100% !important;
    height: 100% !important;
    cursor: pointer;
}

/* Remove Streamlit's negative margin, so elements do not overlap */
.st-key-selected_panel [data-testid="stMarkdownContainer"],
.st-key-gallery [data-testid="stMarkdownContainer"] {
    margin-bottom: 0;
}

/* Results area and skeleton loader */
#results { scroll-margin-top: 70px; }
.skeleton {
    border-radius: 10px;
    background: linear-gradient(
        100deg,
        rgba(128, 128, 128, 0.14) 30%,
        rgba(128, 128, 128, 0.30) 50%,
        rgba(128, 128, 128, 0.14) 70%
    );
    background-size: 200% 100%;
    animation: shimmer 1.2s linear infinite;
}
.skeleton.picture { width: 100%; aspect-ratio: 3 / 4; }
.skeleton.line { height: 14px; margin-top: 12px; }
.skeleton.line.short { width: 60%; }
@keyframes shimmer {
    from { background-position: 200% 0; }
    to { background-position: -200% 0; }
}
@media (max-width: 640px) {
    .st-key-gallery { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    /* No inner scrolling on phones */
    .st-key-finder_panel, .st-key-selected_panel,
    div:has(> .st-key-finder_panel), div:has(> .st-key-selected_panel) {
        height: auto !important;
        flex: 0 0 auto !important;
        overflow: visible !important;
    }
}
@media (prefers-reduced-motion: reduce) {
    .skeleton { animation: none; }
}
.footer {
    text-align: center;
    opacity: 0.6;
    font-size: 0.85rem;
    margin-top: 40px;
    padding-top: 18px;
    border-top: 1px solid rgba(128, 128, 128, 0.22);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================
# 3. LOAD PROJECT FILES
# ==========================================

def load_pickle(path):

    # Only load pickle files that you created or trust
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner="Downloading and loading model files...")
def load_model_data():

    required_files = [
        "Images_features.pkl",
        "filenames.pkl",
        "neighbors.pkl",
    ]

    downloaded_files = {}

    # Dosyaları Hugging Face Model Repo'dan indir
    for filename in required_files:
        downloaded_files[filename] = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            repo_type="model",
            local_dir=str(DATA_DIR)
        )

    if not IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"Images folder not found: {IMAGES_DIR}")

    features = np.asarray(
        load_pickle(downloaded_files["Images_features.pkl"]),
        dtype=np.float32
    )
    neighbors = load_pickle(downloaded_files["neighbors.pkl"])

    # Dosya adlarını temizle (senin kodundaki uyumlu yapı korundu)
    filenames = [
        str(name).replace("\\", "/").split("/")[-1]
        for name in load_pickle(downloaded_files["filenames.pkl"])
    ]

    # Tutarlılık kontrolleri
    if features.ndim != 2:
        raise ValueError(
            f"Images_features.pkl must be 2-dimensional, got {features.shape}"
        )

    if len(filenames) == 0 or len(filenames) != len(features):
        raise ValueError(
            f"filenames.pkl has {len(filenames)} items but "
            f"Images_features.pkl has {len(features)} rows"
        )

    n_fit = getattr(neighbors, "n_samples_fit_", len(features))
    n_dim = getattr(neighbors, "n_features_in_", features.shape[1])

    if n_fit != len(features) or n_dim != features.shape[1]:
        raise ValueError(
            f"neighbors.pkl was fitted on shape ({n_fit}, {n_dim}) but "
            f"features have shape {features.shape}. Fit and save it again."
        )

    return features, filenames, neighbors


def assign_category(catalog):

    # Products outside the 5 groups stay empty (visible under "All")
    category = pd.Series("", index=catalog.index)
    apparel = catalog["masterCategory"] == "Apparel"

    for group in ["Topwear", "Bottomwear", "Dress"]:

        match = (
            (catalog["subCategory"] == group)
            | catalog["articleType"].isin(APPAREL_TYPES[group])
        )

        category[apparel & match] = group

    # Sarees have their own subCategory in this dataset
    category[apparel & (catalog["subCategory"] == "Saree")] = "Dress"

    for group in ["Footwear", "Accessories"]:
        category[catalog["masterCategory"] == group] = group

    return category


@st.cache_data(show_spinner="Loading product catalog...")
def load_catalog(filenames):

    # One row per image, in the same order as filenames
    ids = [Path(name).stem for name in filenames]
    catalog = pd.DataFrame({"id": ids})
    warning = None

    columns = [
        "productDisplayName", "gender", "masterCategory",
        "subCategory", "articleType", "baseColour"
    ]

    if STYLES_PATH.is_file():

        try:

            # Some rows may contain extra commas, they are skipped
            styles = pd.read_csv(
                STYLES_PATH,
                dtype=str,
                on_bad_lines="skip"
            )

            if "id" in styles.columns:

                styles["id"] = styles["id"].str.strip()

                keep = ["id"] + [c for c in columns if c in styles.columns]

                catalog = catalog.merge(
                    styles[keep].drop_duplicates("id"),
                    on="id",
                    how="left"
                )

            else:

                warning = "styles.csv has no 'id' column."

        except Exception as e:

            warning = f"styles.csv could not be read: {e}"

    else:

        warning = "styles.csv not found. Only product IDs are shown."

    for column in columns:

        if column not in catalog.columns:
            catalog[column] = ""

    catalog = catalog.fillna("")
    catalog["category"] = assign_category(catalog)

    return catalog, warning


try:

    ensure_images_folder()
    image_features, filenames, neighbors = load_model_data()
    catalog, catalog_warning = load_catalog(filenames)

except Exception as e:

    st.error(f"Error loading project files: {e}")
    st.info(
        "Keep app.py in the same folder as images/ and the .pkl files. "
        "If a .pkl file cannot be opened, use the same scikit-learn and "
        "NumPy versions as in your notebook."
    )
    st.stop()


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

@st.cache_data(show_spinner=False, max_entries=1000)
def image_to_data_uri(path_str):

    # Create a small thumbnail to keep the page fast
    with Image.open(path_str) as image:

        image = image.convert("RGB")
        image.thumbnail((480, 640))

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88)

    encoded = base64.b64encode(buffer.getvalue()).decode()

    return f"data:image/jpeg;base64,{encoded}"


def safe_text(value):

    return html.escape(str(value)).replace("$", "&#36;")


def product_picture(index):

    product_id = safe_text(catalog.at[index, "id"])

    try:

        uri = image_to_data_uri(str(IMAGES_DIR / filenames[index]))

        return f'<img src="{uri}" alt="Product {product_id}">'

    except (OSError, ValueError):

        # Missing or corrupted image
        return '<div class="missing">Image not available</div>'


def product_card(index, badge=None):

    row = catalog.iloc[index]
    product_id = safe_text(row["id"])
    name = safe_text(row["productDisplayName"] or f"Product {row['id']}")

    labels = [
        str(row[c])
        for c in ["gender", "articleType", "baseColour"]
        if row[c]
    ]
    labels.append(f"ID: {row['id']}")

    pills = "".join(
        f'<span class="pill">{safe_text(label)}</span>'
        for label in labels
    )

    if badge:
        pills = f'<span class="rank">{badge}</span>' + pills

    # Single-line HTML prevents Markdown from showing it as code
    return (
        f'<div class="card">{product_picture(index)}'
        f'<div class="card-name">{name}</div>'
        f'<div class="pills">{pills}</div></div>'
    )


def filter_mask(age_group=ALL, gender=ALL, category=ALL, article_type=ALL):

    mask = np.ones(len(catalog), dtype=bool)

    if age_group != ALL:
        mask &= catalog["gender"].isin(AGE_GROUPS[age_group]).to_numpy()

    selected = {
        "gender": gender,
        "category": category,
        "articleType": article_type,
    }

    for column, value in selected.items():

        if value != ALL:
            mask &= (catalog[column] == value).to_numpy()

    return mask


def filter_products(query, mask):

    query = query.strip()

    if query:

        exact_id = mask & (catalog["id"] == query).to_numpy()

        if exact_id.any():
            return np.flatnonzero(exact_id)

        in_id = catalog["id"].str.contains(query, regex=False)

        in_name = catalog["productDisplayName"].str.contains(
            query, case=False, regex=False
        )

        mask = mask & (in_id | in_name).to_numpy()

    return np.flatnonzero(mask)


def current_mask():

    return filter_mask(
        st.session_state["age_group"],
        st.session_state["gender"],
        st.session_state["category"],
        st.session_state["article_type"]
    )


def pick_random_product():

    pool = filter_products(st.session_state["query"], current_mask())

    if len(pool) > 0:

        position = random.randrange(len(pool))

        # Select the product and open the gallery page that contains it
        st.session_state["selected"] = int(pool[position])
        st.session_state["page"] = position // PAGE_SIZE


def select_product(index):

    st.session_state["selected"] = index


def change_page(step):

    st.session_state["page"] += step


def reset_filters():

    st.session_state["query"] = ""

    for key in FILTER_KEYS:
        st.session_state[key] = ALL


def filters_are_default():

    return not st.session_state.get("query") and all(
        st.session_state.get(key, ALL) == ALL for key in FILTER_KEYS
    )


def sync_selection(matches, signature):

    # When search or filters change, go back to the first gallery page
    if st.session_state.get("signature") == signature:
        return

    st.session_state["signature"] = signature
    st.session_state["page"] = 0

    selected = st.session_state.get("selected")

    if len(matches) > 0 and (selected is None or selected not in matches):
        st.session_state["selected"] = int(matches[0])


def show_gallery(matches):

    total_pages = max(1, -(-len(matches) // PAGE_SIZE))
    page = min(st.session_state["page"], total_pages - 1)
    st.session_state["page"] = page

    visible = matches[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]

    with st.container(key="gallery"):

        for index in map(int, visible):

            is_selected = index == st.session_state.get("selected")
            prefix = "picked" if is_selected else "thumb"
            product_id = catalog.at[index, "id"]

            with st.container(key=f"{prefix}_{index}"):

                st.markdown(
                    f'<div class="thumb">{product_picture(index)}'
                    f'<span>{safe_text(product_id)}</span></div>',
                    unsafe_allow_html=True
                )

                st.button(
                    f"Select product {product_id}",
                    key=f"pick_{index}",
                    on_click=select_product,
                    args=(index,)
                )

    previous, info, following, shuffle = st.columns(
        [1, 2, 1, 1.3], vertical_alignment="center"
    )

    with previous:
        st.button(
            "◀ Prev",
            key="previous_page",
            on_click=change_page,
            args=(-1,),
            disabled=page == 0
        )

    with info:
        st.caption(f"Page {page + 1:,} of {total_pages:,}")

    with following:
        st.button(
            "Next ▶",
            key="next_page",
            on_click=change_page,
            args=(1,),
            disabled=page >= total_pages - 1
        )

    with shuffle:
        st.button(
            "🎲 Random",
            key="random_button",
            on_click=pick_random_product
        )


def dependent_selectbox(label, key, values, format_func=str):

    options = [ALL] + values

    # Reset the old choice if it is not valid for the new parent filter
    if st.session_state.get(key, ALL) not in options:
        st.session_state[key] = ALL

    return st.selectbox(
        label,
        options,
        key=key,
        format_func=format_func
    )


def available_values(column, mask):

    return sorted(v for v in catalog.loc[mask, column].unique() if v)


# ==========================================
# 5. SIMILAR PRODUCT RECOMMENDATION
# ==========================================

def recommend_products(selected_index):

    input_features = image_features[selected_index].reshape(1, -1)

    # One extra neighbor, because the product itself is usually returned
    n_neighbors = min(TOP_N + 1, len(image_features))

    _, indices = neighbors.kneighbors(
        input_features,
        n_neighbors=n_neighbors
    )

    return [
        int(idx)
        for idx in indices[0]
        if int(idx) != selected_index
    ][:TOP_N]


def results_html(cards):

    return (
        '<div id="results"><hr>'
        '<div class="section-title">✨ Similar Products</div>'
        f'<div class="product-grid">{cards}</div></div>'
    )


def skeleton_html():

    card = (
        '<div class="card"><div class="skeleton picture"></div>'
        '<div class="skeleton line"></div>'
        '<div class="skeleton line short"></div></div>'
    )

    return results_html(card * TOP_N)


def scroll_to_results():

    # The timestamp makes the script run again on every click
    st.html(
        f"""
        <script>
        // {time.time_ns()}
        (function scroll(tries) {{
            const target = document.getElementById("results");
            const reduce = window.matchMedia(
                "(prefers-reduced-motion: reduce)"
            ).matches;
            if (target) {{
                target.scrollIntoView({{
                    behavior: reduce ? "auto" : "smooth",
                    block: "start"
                }});
            }} else if (tries > 0) {{
                setTimeout(() => scroll(tries - 1), 50);
            }}
        }})(40);
        </script>
        """,
        unsafe_allow_javascript=True
    )


# ==========================================
# 6. APPLICATION INTERFACE
# ==========================================

st.markdown(
    '<div class="hero" style="text-align: center; display: flex; flex-direction: column; align-items: center;">'
    '<h1 style="margin: 0; padding: 0;">👗 Fashion Recommendation System</h1>'
    '<p style="margin: 0.6rem auto 0 auto; max-width: none; font-size: 0.98rem; line-height: 1.5;">'
    'Select a fashion product to discover visually similar items using Deep Learning powered by ResNet50, Transfer Learning, and NearestNeighbors.'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)

if catalog_warning:
    st.warning(catalog_warning)


col1, col2 = st.columns([1, 2], gap="large")

with col2:

    with st.container(border=True, height=PANEL_HEIGHT, key="finder_panel"):

        title, reset = st.columns([3, 1], vertical_alignment="center")

        with title:
            st.markdown(
                '<div class="section-title">🔎 Find a Product</div>',
                unsafe_allow_html=True
            )

        with reset:
            st.button(
                "↺ Reset filters",
                key="reset_button",
                on_click=reset_filters,
                disabled=filters_are_default(),
                width="stretch"
            )

        query = st_keyup(
            "Search by product ID or name",
            key="query",
            debounce=300,
            placeholder="Results update as you type.",
        ) or ""

        filter1, filter2, filter3, filter4 = st.columns(4)

        with filter1:
            age_group = dependent_selectbox(
                "Age group", "age_group", list(AGE_GROUPS)
            )

        with filter2:
            genders = available_values("gender", filter_mask(age_group))
            gender = dependent_selectbox("Gender", "gender", genders)

        with filter3:
            present = available_values(
                "category", filter_mask(age_group, gender)
            )
            category = dependent_selectbox(
                "Category",
                "category",
                [c for c in CATEGORY_LABELS if c in present],
                format_func=lambda c: CATEGORY_LABELS.get(c, c)
            )

        with filter4:
            types = available_values(
                "articleType", filter_mask(age_group, gender, category)
            )
            article_type = dependent_selectbox(
                "Product type", "article_type", types
            )

        matches = filter_products(query, current_mask())

        sync_selection(
            matches,
            (query.strip(), age_group, gender, category, article_type)
        )

        if len(matches) > 0:

            st.caption(
                f"**{len(matches):,} products** match your search and "
                "filters combined. Click an image to select it."
            )

            show_gallery(matches)

        else:

            st.info(
                "No product matches the search and filters combined. "
                "Change them or press Reset filters."
            )


selected_index = st.session_state.get("selected")

with col1:

    with st.container(border=True, height=PANEL_HEIGHT, key="selected_panel"):

        st.markdown(
            '<div class="section-title">🛍️ Selected Product</div>',
            unsafe_allow_html=True
        )

        if selected_index is not None:

            st.markdown(
                product_card(selected_index),
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                '<div class="card"><div class="missing">'
                'No product selected</div></div>',
                unsafe_allow_html=True
            )

        recommend_button = st.button(
            "✨ Find Similar Products",
            type="primary",
            key="find_button",
            disabled=selected_index is None
        )


# ==========================================
# 7. DISPLAY RECOMMENDATIONS
# ==========================================

results_area = st.empty()


def render_recommendations(indices):

    return results_html("".join(
        product_card(idx, badge=f"#{rank}")
        for rank, idx in enumerate(indices, start=1)
    ))


if recommend_button and selected_index is not None:

    results_area.markdown(skeleton_html(), unsafe_allow_html=True)
    scroll_to_results()
    started = time.monotonic()

    try:

        recommendations = recommend_products(selected_index)
        content = render_recommendations(recommendations)

        # The search can be very fast, so keep the skeleton visible briefly
        time.sleep(max(0, SKELETON_SECONDS - (time.monotonic() - started)))

        results_area.markdown(content, unsafe_allow_html=True)

        st.session_state["recommendations"] = recommendations
        st.session_state["selected_product"] = selected_index

    except Exception as e:

        results_area.error(f"Recommendation error: {e}")

elif (
    selected_index is not None
    and st.session_state.get("selected_product") == selected_index
):

    results_area.markdown(
        render_recommendations(st.session_state["recommendations"]),
        unsafe_allow_html=True
    )

st.markdown("""
<style>
.custom-footer {
    margin-top: 3rem;
    padding: 1.5rem 0 0.5rem 0;
    border-top: 1px solid rgba(255, 255, 255, 0.1);
    text-align: center;
    color: #8b949e;
    font-size: 0.85rem;
}
.custom-footer .copyright-row {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}
.custom-footer a.github-link {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: #e5e7eb;
    text-decoration: none;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    transition: all 0.2s ease;
}
.custom-footer a.github-link:hover {
    color: #ffffff;
    border-color: #d946ef;
    background: rgba(217, 70, 239, 0.15);
}
</style>

<div class="custom-footer">
<div class="copyright-row">
<span>© 2026 Mustafa Can Seyhan. All rights reserved.</span>
<span>•</span>
<a class="github-link" href="https://github.com/mustafa-can-s-tech" target="_blank" rel="noopener noreferrer">
<svg height="15" width="15" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path>
</svg>
<span>mustafa-can-s-tech</span>
</a>
</div>
</div>
""", unsafe_allow_html=True)