"""Page 2 - Data: sample rows, class balance, images, pixel statistics."""
import numpy as np
import streamlit as st

from src import charts
from src.data import SOURCE, SOURCE_URL
from views.common import get_raw, show_chart, show_png
from views.theme import page_header


def render(cfg):
    page_header("Data", f"Source: {SOURCE}")
    X_df, y = get_raw()
    X, labels = X_df.values, y.values.astype(int)

    c = st.columns(4)
    c[0].metric("Images", f"{X.shape[0]:,}")
    c[1].metric("Features (pixels)", X.shape[1])
    c[2].metric("Classes", len(np.unique(labels)))
    c[3].metric("Pixels that are always 0", int((X.max(axis=0) == 0).sum()))

    t1, t2, t3, t4 = st.tabs(["Sample rows", "Class balance", "Images", "Pixel statistics"])
    with t1:
        n = st.slider("Rows to show", 5, 50, 10)
        table = X_df.head(n).copy()
        table.insert(0, "label", y.head(n))
        st.dataframe(table, height=330)
        st.caption("Each row is one 28x28 image flattened into 784 numbers (0 = black background, "
                   "255 = white ink). `label` is the real digit.")
    with t2:
        counts = y.value_counts().sort_index()
        left, right = st.columns([3, 1])
        with left:
            show_chart(charts.class_balance(counts))
        with right:
            st.dataframe(counts.rename("images"), height=330)
        st.info("The digits are almost balanced, so accuracy is a fair metric. We still use a "
                "stratified split so train and test keep the same proportions.")
    with t3:
        per = st.slider("Examples per digit", 1, 4, 2)
        imgs, titles = [], []
        for k in range(per):
            for digit in range(10):
                imgs.append(X[np.where(labels == digit)[0][k]])
                titles.append(digit)
        show_png(charts.digit_grid_png(imgs, titles), 760)
        st.markdown("**Average image of each digit**")
        show_png(charts.digit_grid_png([X[labels == k].mean(axis=0) for k in range(10)], range(10)), 760)
    with t4:
        c1, c2 = st.columns(2)
        with c1:
            show_png(charts.float_image_png(X.mean(axis=0).reshape(28, 28), "mean pixel value", 3.2), 320)
        with c2:
            show_png(charts.float_image_png(X.var(axis=0).reshape(28, 28), "pixel variance", 3.2), 320)
        st.info("The border pixels are almost always 0: they carry no information. "
                "That is one reason to reduce the dimensions with PCA.")
    st.caption(f"[Dataset page]({SOURCE_URL})")
