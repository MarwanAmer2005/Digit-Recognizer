"""Shared helpers: cached data / models (so nothing is trained twice) and display helpers."""
import json
import time

import streamlit as st

from src.data import load_data, split_data, subsample
from src.models import CLASSIFIERS, CLUSTERERS, cluster_to_digit_map
from src.preprocessing import Preprocessor

TRAIN_SIZES = {"Fast - 10,000 images": 10000, "Full - all training images": 0}


# ------------------------------------------------------------ display helpers
def show_chart(chart):
    """Altair chart that fills the width (works with old and new Streamlit)."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def show_png(png, width=None):
    st.image(png, width=width) if width else st.image(png)


def params_json(params):
    return json.dumps(params, sort_keys=True)


# ------------------------------------------------------------------ cached data
@st.cache_resource(show_spinner="Reading train.csv ...")
def get_raw():
    return load_data()


@st.cache_resource(show_spinner=False)
def get_split():
    """Fixed 80 / 20 stratified split (raw pixels 0-255)."""
    X_df, y_sr = get_raw()
    X, y = X_df.values.astype("float32"), y_sr.values.astype(int)
    X_train, X_test, y_train, y_test = split_data(X, y)
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


@st.cache_resource(show_spinner="Fitting the fixed preprocessing (PCA) ...")
def get_data_for(n_train):
    """Training subset + the fitted preprocessing + preprocessed train / test."""
    d = get_split()
    X_tr, y_tr = (subsample(d["X_train"], d["y_train"], n_train) if n_train
                  else (d["X_train"], d["y_train"]))
    prep = Preprocessor().fit(X_tr)                       # fitted on TRAIN only
    return {"prep": prep, "X_train_raw": X_tr, "y_train": y_tr, "F_train": prep.transform(X_tr),
            "X_test_raw": d["X_test"], "y_test": d["y_test"], "F_test": prep.transform(d["X_test"])}


@st.cache_resource(show_spinner="Training the classifier ...")
def get_classifier(n_train, name, p_json):
    from src.evaluation import metrics_dict
    f, entry, params = get_data_for(n_train), CLASSIFIERS[name], json.loads(p_json)
    t0 = time.perf_counter()
    model = entry["train"](f["F_train"], f["y_train"], **params)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(f["F_test"])
    pred_time = time.perf_counter() - t0
    conf = model.predict_proba(f["F_test"]).max(axis=1) if hasattr(model, "predict_proba") else None
    return {"model": model, "pred": pred, "conf": conf,
            "metrics": {**metrics_dict(f["y_test"], pred),
                        "Train time (s)": fit_time, "Predict time (s)": pred_time}}


@st.cache_resource(show_spinner="Clustering ...")
def get_clusterer(n_train, name, p_json):
    f, entry, params = get_data_for(n_train), CLUSTERERS[name], json.loads(p_json)
    model = entry["train"](f["F_train"], **params)
    labels_train = model.labels_
    return {"model": model, "labels_train": labels_train,
            "mapping": cluster_to_digit_map(model, f["y_train"]),
            "labels_test": model.predict(f["F_test"])}


# ------------------------------------------------------------------- sidebar
def _widgets(entry, prefix):
    """Turn the registry description of the parameters into sidebar widgets."""
    out = {}
    for pname, spec in entry["params"].items():
        key = f"{prefix}_{pname}"
        if spec["type"] == "slider":
            out[pname] = st.sidebar.slider(pname, spec["min"], spec["max"], spec["default"], key=key)
        else:
            opts = spec["options"]
            out[pname] = st.sidebar.selectbox(pname, opts, index=opts.index(spec["default"]), key=key)
    return out


def sidebar_models():
    """Model choices (the dynamic part of the dashboard)."""
    st.sidebar.markdown("#### Classifier")
    clf = st.sidebar.selectbox("Model", list(CLASSIFIERS), key="clf")
    clf_params = _widgets(CLASSIFIERS[clf], f"clf_{clf}")
    st.sidebar.markdown("#### Clustering")
    clu = st.sidebar.selectbox("Algorithm", list(CLUSTERERS), key="clu")
    clu_params = _widgets(CLUSTERERS[clu], f"clu_{clu}")
    st.sidebar.markdown("#### Training set")
    size_label = st.sidebar.radio("Training images", list(TRAIN_SIZES), key="size",
                                  label_visibility="collapsed")
    st.sidebar.caption("Fast = quicker training. Full = best accuracy (the SVM takes longer).")
    return {"clf": clf, "clf_params": clf_params, "clu": clu, "clu_params": clu_params,
            "n_train": TRAIN_SIZES[size_label]}
