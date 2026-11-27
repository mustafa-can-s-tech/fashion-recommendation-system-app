<div align="center">

# 👗 Fashion Recommendation System

**Deep Learning-Powered Visual Similarity Search Engine**

[![Python](https://shields.io)](https://python.org)
[![TensorFlow](https://shields.io)](https://tensorflow.org)
[![Scikit-Learn](https://shields.io)](https://scikit-learn.org)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![Hugging Face](https://shields.io)](https://huggingface.co)
[![Docker](https://shields.io)](https://docker.com)

*Select a fashion product from a catalog of **44,441 items** and instantly discover **5 visually similar products** using Convolutional Neural Networks and Nearest Neighbor search.*

</div>

---

## 🌟 Project Overview

This application is an end-to-end, image-based fashion recommendation system developed using **Deep Learning** and **Computer Vision**. Instead of relying solely on text tags, the engine analyzes visual attributes—such as texture, color, cut, and pattern—to retrieve the closest visual matches in real time.

To keep the repository lightweight and scalable, precomputed embeddings, trained neighbor indices, and image archives are hosted on **Hugging Face Model Hub** and dynamically fetched at runtime via `huggingface_hub`.

### ✨ Key Features
* **Smart Multi-Criteria Filtering:** Filter products dynamically by Age Group (`Adults`, `Kids`), Gender, Category (`Topwear`, `Bottomwear`, `Dress`, `Footwear`, `Accessories`), and Product Type.
* **Real-Time Live Search & Shuffle:** Search instantly by product ID or display name with debounced input, or explore the catalog with a single click using the **Random** selector.
* **Cloud-Backed Model Storage:** Automatically downloads and caches model artifacts (`Images_features.pkl`, `neighbors.pkl`, `filenames.pkl`, and `images.zip`) from Hugging Face on first launch.
* **Modern & Responsive UI:** Built with custom CSS, skeleton loading animations, base64 thumbnail caching, and adaptive grid layouts.

---

## 🧠 System Architecture & Pipeline

The system separates **Offline Feature Extraction** (Jupyter Notebook) from **Online Similarity Retrieval** (Streamlit App):

```text
[44,441 Product Images (224x224x3)]
                 │
                 ▼
[ResNet50 Backbone (ImageNet Weights, Top Excluded)]
                 │
                 ▼
[GlobalMaxPooling2D] ──► 2048-D Feature Vector
                 │
                 ▼
[L2 Normalization] ──► Unit Vector Embedding
                 │
                 ▼
[Hugging Face Model Hub] ──► Dynamic Download & Local Cache
                 │
                 ▼
[NearestNeighbors (Euclidean Distance)] ──► Top 5 Visually Similar Items
```

### 1. Feature Extraction (`ResNet50`)
* **Backbone:** Pretrained **ResNet50** on ImageNet with the classification head removed (`include_top=False`) and frozen weights (`trainable=False`).
* **Pooling:** `GlobalMaxPooling2D` condenses spatial feature maps into a compact **2048-dimensional** representation per product.
* **Normalization:** Feature vectors are L2-normalized (`norm(v)`) so that Euclidean distance accurately reflects visual cosine similarity.

### 2. Similarity Engine (`NearestNeighbors`)
```python
NearestNeighbors(
    n_neighbors=6,      # Fetches 6 neighbors (1 selected item + 5 recommendations)
    algorithm="brute",  # Exact distance computation across normalized embeddings
    metric="euclidean"  # Optimal metric for L2-normalized feature vectors
)
```

---

## 🛠️ Tech Stack

| Domain | Technologies |
| :--- | :--- |
| **Deep Learning & CV** | TensorFlow, Keras, ResNet50 (Transfer Learning), Pillow (PIL) |
| **Machine Learning & Data** | Scikit-learn (`NearestNeighbors`), NumPy, Pandas |
| **Frontend & UI** | Streamlit, Custom HTML5 / CSS3, `st-keyup` |
| **Model Hosting & Storage** | Hugging Face Hub (`hf_hub_download`) |
| **Deployment & DevOps** | Docker (Python 3.14-slim), Hugging Face Spaces |

---

## 📦 Model Repository & Dataset

* **Pretrained Embeddings & Artifacts:** Hosted on Hugging Face at [mustafa-can-s-tech/fashion-recommendation-system-resnet50](https://huggingface.co) (`CC-BY-NC-ND-4.0`).
* **Source Dataset:** Trained and indexed on [Kaggle — Fashion Product Images (Small)](https://kaggle.com) (**44,441** product images paired with `styles.csv` metadata).

---

## 🚀 Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/mustafa-can-s-tech
cd fashion-recommendation-system-app
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Application
*(Ensure `styles.csv` is placed in the project root directory; model files and images will be downloaded automatically from Hugging Face on startup.)*
```bash
streamlit run app.py
```

### 🐳 Run with Docker
```bash
docker build -t fashion-recommender .
docker run -p 7860:7860 fashion-recommender
```

---

## 📄 License

The source code in this repository is licensed under the **CC-BY-NC-ND-4.0** — see the [LICENSE](LICENSE) file for details.  
The hosted model weights and extracted feature artifacts on Hugging Face are licensed under **CC-BY-NC-ND-4.0**.

---

<div align="center">
  <sub>Developed by <a href="https://github.com/mustafa-can-s-tech"><b>Mustafa Can Seyhan</b></a> • © 2026</sub>
</div>
