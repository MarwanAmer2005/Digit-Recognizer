"""Charts. Altair charts follow the light / dark theme automatically.
Digit pictures are drawn with matplotlib on a white card (readable in both themes)."""
import io

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACCENT = "#4f46e5"      # indigo
TEAL = "#14b8a6"
AMBER = "#f59e0b"
DIGIT_COLORS = ["#4f46e5", "#14b8a6", "#f59e0b", "#ef4444", "#8b5cf6",
                "#0ea5e9", "#84cc16", "#ec4899", "#64748b", "#f97316"]
DIGITS = [str(i) for i in range(10)]


# ------------------------------------------------------------------ Altair
def class_balance(counts):
    df = pd.DataFrame({"digit": counts.index.astype(str), "images": counts.values})
    return (alt.Chart(df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=ACCENT)
            .encode(x=alt.X("digit:N", title="Digit", sort=DIGITS, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("images:Q", title="Number of images"),
                    tooltip=["digit", "images"]).properties(height=260))


def probability_bars(classes, probs, predicted):
    df = pd.DataFrame({"digit": [str(c) for c in classes], "probability": probs,
                       "chosen": [int(c) == int(predicted) for c in classes]})
    return (alt.Chart(df).mark_bar(cornerRadiusEnd=6)
            .encode(y=alt.Y("digit:N", title="Digit", sort=DIGITS),
                    x=alt.X("probability:Q", title="Probability", scale=alt.Scale(domain=[0, 1]),
                            axis=alt.Axis(format="%")),
                    color=alt.condition("datum.chosen", alt.value(ACCENT), alt.value("#a5b4fc66")),
                    tooltip=["digit", alt.Tooltip("probability:Q", format=".1%")])
            .properties(height=280))


def confusion_heatmap(cm, normalize=False):
    cm = np.asarray(cm)
    vals = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    rows = [{"true": str(i), "predicted": str(j), "value": float(vals[i, j]),
             "label": (f"{vals[i, j]:.0%}" if normalize else str(int(cm[i, j]))) if cm[i, j] else "",
             "count": int(cm[i, j])} for i in range(cm.shape[0]) for j in range(cm.shape[1])]
    df = pd.DataFrame(rows)
    thr = float(vals.max()) / 2
    base = alt.Chart(df).encode(x=alt.X("predicted:N", sort=DIGITS, title="Predicted",
                                        axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("true:N", sort=DIGITS, title="True digit"))
    heat = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("value:Q", scale=alt.Scale(range=["#f5f3ff", ACCENT]), legend=None),
        tooltip=["true", "predicted", "count"])
    text = base.mark_text(fontSize=11).encode(
        text="label:N",
        color=alt.condition(alt.datum.value > thr, alt.value("white"), alt.value("#1e1b4b")))
    return (heat + text).properties(height=420)


def metric_bars(df):
    """Grouped bars: models x (Accuracy, Precision, Recall, F1)."""
    long = df[["Accuracy", "Precision", "Recall", "F1"]].reset_index(names="model").melt(
        "model", var_name="metric", value_name="score")
    return (alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="metric:N",
                    y=alt.Y("score:Q", title=None, scale=alt.Scale(domain=[0.5, 1])),
                    color=alt.Color("metric:N", scale=alt.Scale(range=[ACCENT, TEAL, AMBER, "#ec4899"])),
                    tooltip=["model", "metric", alt.Tooltip("score:Q", format=".2%")])
            .properties(height=300))


def line_with_rule(df, x, y, title, rule=None):
    line = alt.Chart(df).mark_line(point=True, color=ACCENT).encode(
        x=alt.X(f"{x}:Q", title=x, axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{y}:Q", title=title, scale=alt.Scale(zero=False)),
        tooltip=[x, alt.Tooltip(f"{y}:Q", format=".4f")])
    if rule is None:
        return line.properties(height=240)
    r = alt.Chart(pd.DataFrame({x: [rule]})).mark_rule(color=AMBER, strokeDash=[5, 4]).encode(x=f"{x}:Q")
    return (line + r).properties(height=240)


def scatter_2d(Z, labels, point=None, label_name="digit"):
    n = min(len(Z), 3000)
    idx = np.random.default_rng(0).choice(len(Z), n, replace=False)
    df = pd.DataFrame({"PC1": Z[idx, 0], "PC2": Z[idx, 1], label_name: np.asarray(labels)[idx].astype(str)})
    order = sorted(df[label_name].unique(), key=lambda s: int(s))
    pts = alt.Chart(df).mark_circle(size=26, opacity=0.6).encode(
        x="PC1:Q", y="PC2:Q",
        color=alt.Color(f"{label_name}:N", sort=order,
                        scale=alt.Scale(domain=order, range=DIGIT_COLORS[:len(order)] +
                                        ["#94a3b8"] * max(0, len(order) - 10))),
        tooltip=[label_name])
    if point is None:
        return pts.properties(height=380)
    me = alt.Chart(pd.DataFrame({"PC1": [point[0]], "PC2": [point[1]], "name": ["your input"]})).mark_point(
        shape="diamond", size=320, filled=True, color=AMBER, stroke="black", strokeWidth=1.5).encode(
        x="PC1:Q", y="PC2:Q", tooltip=["name"])
    return (pts + me).properties(height=380)


def histogram(values, title, max_bins=30, color=ACCENT):
    df = pd.DataFrame({"value": values})
    return (alt.Chart(df).mark_bar(color=color, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(x=alt.X("value:Q", bin=alt.Bin(maxbins=max_bins), title=title),
                    y=alt.Y("count():Q", title="Pixels")).properties(height=200))


# ------------------------------------------------------- digit pictures (PNG)
def _png(fig, dpi=140):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def digit_png(img, title=None, size=2.2, vmax=255):
    """One 28x28 picture. NaN (missing) pixels are red."""
    fig, ax = plt.subplots(figsize=(size, size))
    cmap = plt.get_cmap("gray_r").copy()
    cmap.set_bad("#ef4444")
    ax.imshow(np.ma.masked_invalid(np.asarray(img).reshape(28, 28)), cmap=cmap, vmin=0, vmax=vmax)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return _png(fig)


def digit_grid_png(images, titles, ncols=10, cell=1.0, vmax=255, vmin=0, cmap="gray_r"):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * cell, nrows * (cell + 0.3)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, im, t in zip(axes.ravel(), images, titles):
        ax.imshow(np.asarray(im).reshape(28, 28), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(str(t), fontsize=8)
    fig.tight_layout()
    return _png(fig)


def float_image_png(img, title=None, size=2.2, cmap="gray_r"):
    """Any 2D array (e.g. the HOG picture) scaled to its own range."""
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(img, cmap=cmap)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return _png(fig)
