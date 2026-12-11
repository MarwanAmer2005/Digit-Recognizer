"""Page 6 - Predict: draw / upload / pick an image -> class + probability + cluster."""
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import charts
from src.canvas_component import digit_canvas
from src.explain import nearest_examples, pca_2d
from src.models import CLASSIFIERS, default_params
from src.preprocessing import image_to_digit
from views.common import get_classifier, get_clusterer, get_data_for, params_json, show_chart, show_png
from views.theme import page_header


def _read_input(f):
    """Returns (28x28 image with values 0-255, description) or (None, '')."""
    mode = st.radio("Input", ["✏️ Draw", "📁 Upload", "🧪 Test image"], horizontal=True,
                    label_visibility="collapsed")
    if mode.endswith("Draw"):
        brush = st.slider("Brush size", 14, 32, 22)
        pad = digit_canvas("pad", brush=brush)
        if pad is not None:
            return image_to_digit(pad, invert=False)[0], "drawn"
        st.caption("Draw one big digit in the middle of the box.")
    elif mode.endswith("Upload"):
        up = st.file_uploader("PNG / JPG with one digit", type=["png", "jpg", "jpeg"])
        if up is not None:
            return image_to_digit(np.asarray(Image.open(up).convert("RGBA")))[0], "uploaded"
    else:
        i = st.slider("Test image number", 0, len(f["y_test"]) - 1, 0)
        st.caption(f"Real digit: **{f['y_test'][i]}**")
        return f["X_test_raw"][i].reshape(28, 28), f"test image {i}"
    return None, ""


def render(cfg):
    n, name = cfg["n_train"], cfg["clf"]
    f = get_data_for(n)
    page_header("Live prediction", "Give the system a digit and it answers with a class, "
                                   "a probability and a cluster.")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("##### 1 · Your digit")
        img, source = _read_input(f)

    with right:
        st.markdown("##### 2 · The answer")
        if img is None or img.max() == 0:
            st.info("Draw, upload or choose a digit to get an answer.")
            return
        x = img.reshape(1, -1)
        feats = f["prep"].transform(x)                       # the same fixed preprocessing

        clf = get_classifier(n, name, params_json(cfg["clf_params"]))["model"]
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(feats)[0]
            pred = int(clf.classes_[probs.argmax()])
            confidence = float(probs.max())
        else:
            pred, probs, confidence = int(clf.predict(feats)[0]), None, None
        cl = get_clusterer(n, cfg["clu"], params_json(cfg["clu_params"]))
        cid = int(cl["model"].predict(feats)[0])

        a, b, c = st.columns([1, 1, 1])
        with a:
            show_png(charts.digit_png(img, "what the model sees", 2.2), 170)
        b.metric(f"Predicted digit ({name})", pred)
        if confidence is not None:
            b.caption(f"confidence **{confidence:.0%}**")
        c.metric(f"Cluster ({cfg['clu']})", f"C{cid}")
        c.caption(f"mostly digit **{cl['mapping'].get(cid, '?')}**")
        if confidence is not None and confidence < 0.6:
            st.warning("Low confidence: the model is unsure. Try a bigger, clearer digit.")
        if probs is not None:
            show_chart(charts.probability_bars(clf.classes_, probs, pred))

    st.divider()
    st.markdown("##### 3 · Why this answer?")
    t1, t2, t3 = st.tabs(["Nearest examples", "Where it sits in the data", "What do all the models say?"])
    with t1:
        idx, dist, labs = nearest_examples(f["F_train"], f["y_train"], feats, k=6)
        show_png(charts.digit_grid_png([f["X_train_raw"][i] for i in idx],
                                       [f"{l} (d={d:.1f})" for l, d in zip(labs, dist)],
                                       ncols=6, cell=1.3), 640)
        st.caption("The training images most similar to your digit. If they are all the same digit, "
                   "the answer is safe.")
    with t2:
        _, Z = pca_2d(f["F_train"])
        pca2, _ = pca_2d(f["F_train"])
        show_chart(charts.scatter_2d(Z, f["y_train"], point=pca2.transform(feats)[0]))
        st.caption("2D map of the training images. The diamond is your digit.")
    with t3:
        if st.button("Ask every classifier"):
            rows = []
            with st.spinner("Training the classifiers that are not ready yet ..."):
                for mname, entry in CLASSIFIERS.items():
                    p = cfg["clf_params"] if mname == name else default_params(entry)
                    m = get_classifier(n, mname, params_json(p))["model"]
                    pr = m.predict_proba(feats)[0] if hasattr(m, "predict_proba") else None
                    rows.append({"model": mname, "prediction": int(m.predict(feats)[0]),
                                 "confidence": None if pr is None else round(float(pr.max()) * 100, 1)})
            st.session_state["votes"] = pd.DataFrame(rows)
        if "votes" in st.session_state:
            st.dataframe(st.session_state["votes"], hide_index=True,
                         column_config={"confidence": st.column_config.NumberColumn(format="%.1f%%")})
