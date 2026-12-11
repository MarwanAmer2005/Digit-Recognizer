"""Page 5 - Clustering: choose k, describe each cluster, compare with the real digits."""
import pandas as pd
import streamlit as st

from src import charts
from src.clustering import cluster_digit_table, cluster_mean_images, cluster_summary, sweep_k
from src.evaluation import clustering_scores
from src.explain import pca_2d
from src.models import CLUSTERERS
from views.common import get_clusterer, get_data_for, params_json, show_chart, show_png
from views.theme import page_header


def render(cfg):
    name, params, n = cfg["clu"], cfg["clu_params"], cfg["n_train"]
    f = get_data_for(n)
    page_header("Clustering", f"{name} groups similar images WITHOUT looking at the labels. "
                              "Labels are only used afterwards to check the result.")
    cl = get_clusterer(n, name, params_json(params))
    labels, mapping = cl["labels_train"], cl["mapping"]
    k = len(mapping)

    # quality
    test_mapped = pd.Series(cl["labels_test"]).map(mapping).values
    acc = float((test_mapped == f["y_test"]).mean())
    scores = clustering_scores(labels, f["y_train"])
    c = st.columns(4)
    c[0].metric("Clusters (k)", k)
    c[1].metric("Mapped accuracy (test)", f"{acc:.2%}")
    c[2].metric("ARI", f"{scores['ARI']:.3f}")
    c[3].metric("NMI", f"{scores['NMI']:.3f}")
    st.caption("Mapped accuracy: every cluster is named after its most frequent true digit, then we "
               "compare with the real digits. ARI / NMI: 1 = perfect agreement, 0 = random.")

    t1, t2, t3 = st.tabs(["Choosing k", "What is inside each cluster", "Map of the data"])

    with t1:
        st.write("**Elbow**: where the curve starts to bend. **Silhouette**: higher means better "
                 "separated clusters.")
        if st.button("Compute for k = 2 ... 15"):
            with st.spinner("Running the clustering 14 times ..."):
                st.session_state["sweep"] = (n, name, sweep_k(f["F_train"], CLUSTERERS[name]["train"]))
        sw = st.session_state.get("sweep")
        if sw and sw[0] == n and sw[1] == name:
            a, b = st.columns(2)
            with a:
                show_chart(charts.line_with_rule(sw[2], "k", "inertia", "inertia (Elbow)", rule=k))
            with b:
                show_chart(charts.line_with_rule(sw[2], "k", "silhouette", "silhouette", rule=k))
            st.info("Silhouette values are low (below 0.1): the digits overlap, so there is no sharp "
                    "'best' k. We keep k = 10 because there are 10 real digits, which also lets us "
                    "compare clusters with the labels.")
            st.dataframe(sw[2].round(3), hide_index=True, height=220)

    with t2:
        summary = cluster_summary(labels, f["y_train"])
        imgs = cluster_mean_images(labels, f["X_train_raw"])
        titles = [f"C{r.cluster}: digit {r.main_digit} ({r.purity:.0%})" for r in summary.itertuples()]
        show_png(charts.digit_grid_png(imgs, titles, ncols=min(10, len(imgs)), cell=1.15), 900)
        st.caption("Each picture is the average image of a cluster. Title = cluster, its most "
                   "frequent digit and its purity (share of that digit).")
        missing = sorted(set(range(10)) - set(mapping.values()))
        if missing:
            st.warning(f"No cluster is mostly digit {missing}: those digits are spread over clusters "
                       "of look-alike digits (for example 4 / 7 / 9 or 3 / 5 / 8).")
        a, b = st.columns([2, 3])
        with a:
            st.dataframe(summary.assign(purity=(summary.purity * 100).round(1)), hide_index=True)
        with b:
            st.markdown("**Cluster × real digit**")
            st.dataframe(cluster_digit_table(labels, f["y_train"]))

    with t3:
        _, Z = pca_2d(f["F_train"])
        a, b = st.columns(2)
        with a:
            st.markdown("**Coloured by cluster**")
            show_chart(charts.scatter_2d(Z, labels, label_name="cluster"))
        with b:
            st.markdown("**Coloured by real digit**")
            show_chart(charts.scatter_2d(Z, f["y_train"]))
