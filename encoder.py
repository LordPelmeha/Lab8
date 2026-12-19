import sys, pickle, base64
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, '/content')
from encoder import encode_image

DATA_DIR = Path('/content/data')

st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
st.title("🔍 Поиск похожих изображений")
st.caption("Bag of Visual Words: SIFT → K-Means → гистограмма → косинусный kNN")

@st.cache_resource
def load_artifacts():
    with open(DATA_DIR / 'kmeans.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    df = pd.read_csv(DATA_DIR / 'database.csv')
    vectors = np.stack([
        np.frombuffer(base64.b64decode(v), dtype=np.float32)
        for v in df['vector_b64']
    ])
    nn = NearestNeighbors(n_neighbors=20, metric='cosine', algorithm='brute')
    nn.fit(vectors)
    return kmeans, df, nn

kmeans, df, nn = load_artifacts()
st.sidebar.success(f"База: {len(df)} изображений")
st.sidebar.info(f"Кластеров K-Means: {kmeans.n_clusters}")

uploaded_file = st.file_uploader(
    "Выберите изображение...",
    type=["png", "jpg", "jpeg", "webp", "tiff"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image = ImageOps.exif_transpose(image)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Ваше изображение")
        st.image(image, width='stretch')

    k = st.slider("Сколько похожих показать?", 1, 10, 5)

    if st.button("🔎 Найти похожие", type="primary"):
        with st.spinner("Кодируем и ищем..."):
            vec = encode_image(image, kmeans)
            if vec is None:
                st.error("Не удалось извлечь ключевые точки из изображения.")
            else:
                dists, idxs = nn.kneighbors(vec.reshape(1, -1), n_neighbors=k)

                with col2:
                    st.subheader(f"Топ-{k} похожих")
                    n_cols = min(k, 3)
                    rows = (k + n_cols - 1) // n_cols
                    for r in range(rows):
                        cols = st.columns(n_cols)
                        for c in range(n_cols):
                            i = r * n_cols + c
                            if i >= k:
                                break
                            idx = idxs[0][i]
                            dist = dists[0][i]
                            similarity = 1.0 - float(dist)
                            path = df.iloc[idx]['path']
                            try:
                                res = Image.open(path).convert('RGB')
                                with cols[c]:
                                    st.image(res, width='stretch')
                                    st.caption(f"Сходство: {similarity:.3f}")
                            except Exception as e:
                                with cols[c]:
                                    st.write(f"Ошибка: {e}")