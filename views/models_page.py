"""Page 4 - Models: pick any classifier in the sidebar and see how good it is."""
import io

import joblib
import pandas as pd
import streamlit as st

from src import charts
from src.evaluation import confusion, cross_validate, per_class_report
from src.models import CLASSIFIERS, default_params
from src.tuning import grid_search
from views.common import (get_classifier, get_data_for, params_json, show_chart, show_png)
from views.theme import page_header

PCT_COLS = ["Accuracy", "Precision", "Recall", "F1"]


def _pct_table(df):
    """Show metrics as percentages."""
    shown = df.copy()
    for col in PCT_COLS:
        shown[col] = shown[col] * 100
    return st.dataframe(shown, column_config={c: st.column_config.NumberColumn(c, format="%.2f%%")
                                              for c in PCT_COLS})


def render(cfg):
    name, params, n = cfg["clf"], cfg["clf_params"], cfg["n_train"]
    f = get_data_for(n)
    page_header("Models and results", "Choose the model and its settings in the sidebar. "
                                      "Everything below updates.")
    res = get_classifier(n, name, params_json(params))
    m = res["metrics"]

    st.markdown(f'<span class="badge">{name}</span>'
                + "".join(f'<span class="badge green">{k} = {v}</span>' for k, v in params.items())
                + f'<span class="badge">{len(f["y_train"]):,} training images</span>',
                unsafe_allow_html=True)
    st.write("")
    c = st.columns(5)
    for col, key in zip(c, PCT_COLS):
        col.metric(key, f"{m[key]:.2%}")
    c[4].metric("Train time", f"{m['Train time (s)']:.1f} s")
    st.caption(f"Evaluated on {len(f['y_test']):,} test images the model has never seen. "
               "Precision / Recall / F1 are the average over the 10 digits.")

    t1, t2, t3, t4 = st.tabs(["Confusion matrix", "Compare all models", "Tuning and cross-validation",
                              "Errors and export"])

    with t1:
        normalize = st.toggle("Show percentages per true digit (recall)")
        a, b = st.columns([3, 2])
        with a:
            show_chart(charts.confusion_heatmap(confusion(f["y_test"], res["pred"]), normalize))
        with b:
            st.markdown("**Per digit**")
            st.dataframe(per_class_report(f["y_test"], res["pred"]).round(3), height=420)
        st.caption("Rows = true digit, columns = predicted digit. The diagonal is correct; "
                   "everything else is a mistake.")

    with t2:
        st.write("Every classifier on the **same split and preprocessing**. The selected model uses "
                 "your settings, the others use their defaults.")
        store = st.session_state.setdefault("compare", {})
        if st.button("Train and compare all classifiers"):
            with st.spinner("Training every classifier ..."):
                rows = {}
                for mname, entry in CLASSIFIERS.items():
                    p = params if mname == name else default_params(entry)
                    rows[mname] = get_classifier(n, mname, params_json(p))["metrics"]
                store[n] = pd.DataFrame(rows).T
        if n in store:
            table = store[n]
            show_chart(charts.metric_bars(table))
            _pct_table(table)
            best = table["Accuracy"].idxmax()
            st.success(f"Best accuracy: **{best}** ({table.loc[best, 'Accuracy']:.2%}).")

    with t3:
        left, right = st.columns(2)
        with left:
            st.markdown("**5-fold cross-validation**")
            st.caption("The training data is split in 5 parts; each part is used once as a test. "
                       "(Run on a sample of 3,000 training images to stay fast.)")
            if st.button("Run cross-validation"):
                with st.spinner("Cross-validating ..."):
                    st.session_state["cv"] = (name, cross_validate(CLASSIFIERS[name]["train"], params,
                                                                   f["F_train"], f["y_train"]))
            cv = st.session_state.get("cv")
            if cv and cv[0] == name:
                st.metric("CV accuracy", f"{cv[1].mean():.2%}", f"± {cv[1].std():.2%}", delta_color="off")
                st.dataframe(pd.DataFrame({"fold": range(1, 6), "accuracy": cv[1]}).round(4),
                             hide_index=True)
        with right:
            st.markdown("**Hyper-parameter search**")
            st.caption(f"Tries every combination of `{CLASSIFIERS[name]['grid']}` with 3-fold "
                       "cross-validation on 2,000 training images.")
            if st.button("Run the search"):
                with st.spinner("Searching ..."):
                    st.session_state["grid"] = (name, grid_search(CLASSIFIERS[name], f["F_train"],
                                                                  f["y_train"]))
            g = st.session_state.get("grid")
            if g and g[0] == name:
                best = g[1].iloc[0].drop(["cv_accuracy", "std"]).to_dict()
                st.success(f"Best: {best}  →  {g[1].iloc[0]['cv_accuracy']:.2%}")
                st.dataframe(g[1].round(4), hide_index=True, height=260)
                st.caption("Copy the best values into the sidebar to see them on the test set.")

    with t4:
        wrong = (f["y_test"] != res["pred"]).nonzero()[0]
        st.write(f"**{len(wrong)}** wrong predictions out of {len(f['y_test']):,}. "
                 "Title = true → predicted.")
        if len(wrong):
            show = wrong[:20]
            show_png(charts.digit_grid_png([f["X_test_raw"][i] for i in show],
                                           [f"{f['y_test'][i]} → {res['pred'][i]}" for i in show],
                                           ncols=10, cell=1.1), 820)
        out = pd.DataFrame({"true": f["y_test"], "predicted": res["pred"]})
        if res["conf"] is not None:
            out["confidence"] = res["conf"].round(4)
        buf = io.BytesIO()
        joblib.dump({"preprocessor": f["prep"], "model": res["model"]}, buf)
        a, b = st.columns(2)
        a.download_button("Download test predictions (CSV)", out.to_csv(index=False), "predictions.csv")
        b.download_button("Download trained model (.joblib)", buf.getvalue(), f"{name}_model.joblib")
