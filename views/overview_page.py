"""Page 1 - Overview: what the project is and how the pipeline works."""
import streamlit as st

from src.data import SOURCE, SOURCE_URL
from views.common import get_split
from views.theme import card, hero


def render(cfg):
    d = get_split()
    n_train, n_test = len(d["y_train"]), len(d["y_test"])
    hero("Handwritten Digit Recognition Lab",
         "Draw a digit and the system tells you which number it is, and which cluster it belongs to.",
         chips=["KNN", "SVM", "K-means", "PCA", "Live prediction"])

    c = st.columns(5)
    c[0].metric("Images", f"{n_train + n_test:,}")
    c[1].metric("Pixels / image", "784")
    c[2].metric("Classes", "10")
    c[3].metric("Train images", f"{n_train:,}")
    c[4].metric("Test images", f"{n_test:,}")

    st.markdown("### How the system works")
    row1 = st.columns(3)
    with row1[0]:
        card(1, "Data", "42,000 labelled images. We look at them first: class balance, examples, pixel statistics.")
    with row1[1]:
        card(2, "Preprocessing (fixed)", "Missing values, scaling to 0-1 and PCA. Learned on the training set only, "
                                         "so the test set stays untouched.")
    with row1[2]:
        card(3, "Models (you choose)", "KNN and SVM classify the digit. K-means groups similar images "
                                       "without using the labels.")
    st.write("")
    row2 = st.columns(3)
    with row2[0]:
        card(4, "Evaluation", "Accuracy, Precision, Recall, F1, confusion matrix and cross-validation.")
    with row2[1]:
        card(5, "Tuning", "We test k for KNN, and C and the kernel for SVM, and choose k for K-means "
                          "with Elbow and Silhouette.")
    with row2[2]:
        card(6, "Live prediction", "Draw or upload a digit: class + probability + cluster, "
                                   "and why the model answered that.")

    st.markdown("### Where to go")
    st.markdown(
        "- **Data**: look at the dataset.\n"
        "- **Preprocessing**: before / after views of the fixed pipeline.\n"
        "- **Models**: pick any classifier in the sidebar and see its accuracy, confusion matrix and errors.\n"
        "- **Clustering**: K-means, choice of k, and what is inside each cluster.\n"
        "- **Predict**: draw a digit and get a live answer.")
    st.caption(f"Dataset source: [{SOURCE}]({SOURCE_URL}). Educational project.")
