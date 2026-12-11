"""Page 3 - Preprocessing (static): before / after views of the fixed pipeline."""
import numpy as np
import pandas as pd
import streamlit as st

from src import charts
from src.data import inject_missing
from src.preprocessing import PCA_VARIANCE, count_missing, hog_image
from views.common import get_data_for, get_raw, show_chart, show_png
from views.theme import page_header


def render(cfg):
    page_header("Preprocessing", "The same fixed pipeline is used for every model. "
                                 "It is fitted on the training images only.")
    f = get_data_for(cfg["n_train"])
    prep = f["prep"]
    X_df, _ = get_raw()

    st.markdown(
        '<span class="badge">1 impute</span><span class="badge">2 scale 0-1</span>'
        f'<span class="badge green">3 PCA {PCA_VARIANCE:.0%}</span>', unsafe_allow_html=True)
    st.write("")
    c = st.columns(3)
    c[0].metric("Missing values in the data", count_missing(X_df))
    c[1].metric("Features before PCA", 784)
    c[2].metric("Features after PCA", prep.n_components,
                f"-{1 - prep.n_components / 784:.0%}", delta_color="off")

    t1, t2, t3, t4 = st.tabs(["1 · Missing values", "2 · Scaling", "3 · PCA", "Features we explored (HOG)"])

    with t1:
        st.write("This dataset has no missing values, so we **simulate** some to show that the "
                 "pipeline can handle them: missing pixels are replaced by the median of the "
                 "training set.")
        frac = st.slider("Share of pixels removed", 0.0, 0.5, 0.15, 0.05)
        i = st.slider("Test image", 0, len(f["y_test"]) - 1, 3, key="miss_i")
        original = f["X_test_raw"][i]
        broken = inject_missing(original.reshape(1, -1), frac)[0]
        fixed = prep.imputer_.transform(broken.reshape(1, -1))[0]
        a, b, c3 = st.columns(3)
        with a:
            show_png(charts.digit_png(original, "original"), 230)
        with b:
            show_png(charts.digit_png(broken, "with missing pixels (red)"), 230)
        with c3:
            show_png(charts.digit_png(fixed, "after imputation"), 230)
        st.caption(f"Missing before: {int(np.isnan(broken).sum())}  ·  after: {int(np.isnan(fixed).sum())}")

    with t2:
        st.write("Pixels go from **0-255** to **0-1** by dividing by 255. The range is known in "
                 "advance, so nothing is learned from the data and there is no leakage.")
        sample = f["X_train_raw"][:2000]
        nonzero = sample[sample > 0]
        a, b = st.columns(2)
        with a:
            st.markdown("**Before** (ink pixels)")
            show_chart(charts.histogram(nonzero.ravel()[:50000], "pixel value (0-255)", color="#94a3b8"))
        with b:
            st.markdown("**After**")
            show_chart(charts.histogram((nonzero / 255.0).ravel()[:50000], "pixel value (0-1)"))
        st.caption(f"{(sample == 0).mean():.0%} of the pixels are exactly 0 (background).")
        d = pd.DataFrame({"": ["min", "max", "mean"],
                          "before": [sample.min(), sample.max(), sample.mean()],
                          "after": [sample.min() / 255, sample.max() / 255, sample.mean() / 255]})
        st.dataframe(d.round(3), hide_index=True)

    with t3:
        pca = prep.pca_
        cum = np.cumsum(pca.explained_variance_ratio_)
        st.write(f"PCA replaces the 784 pixels with **{prep.n_components} numbers** that keep "
                 f"**{PCA_VARIANCE:.0%}** of the variation between images. KNN and SVM become faster "
                 "and less sensitive to noise.")
        a, b = st.columns([3, 2])
        with a:
            vdf = pd.DataFrame({"components": range(1, len(cum) + 1), "variance": cum})
            show_chart(charts.line_with_rule(vdf, "components", "variance", "explained variance",
                                             rule=prep.n_components))
        with b:
            st.markdown("**First 10 components** (the main 'patterns' PCA found)")
            comps = [pca.components_[k].reshape(28, 28) for k in range(10)]
            lim = max(float(np.abs(comp).max()) for comp in comps)
            show_png(charts.digit_grid_png(comps, [f"PC{k + 1}" for k in range(10)], ncols=5,
                                           vmax=lim, vmin=-lim, cmap="RdBu_r"), 380)

    with t4:
        st.write("We also tested **HOG** (it describes the direction of the strokes). It did not "
                 "give a real gain, so the final pipeline keeps the simpler PCA.")
        i = st.slider("Image", 0, 200, 7, key="hog_i")
        img = f["X_train_raw"][i]
        a, b = st.columns(2)
        with a:
            show_png(charts.digit_png(img, f"digit {f['y_train'][i]}"), 230)
        with b:
            show_png(charts.float_image_png(hog_image(img), "what HOG sees"), 230)
        st.markdown("**Our experiment** (full training set, test accuracy)")
        st.dataframe(pd.DataFrame({
            "Model": ["KNN", "SVM"],
            "PCA on pixels (153 features)": ["96.85%", "98.18%"],
            "HOG (324 features)": ["96.67%", "98.33%"]}), hide_index=True)
