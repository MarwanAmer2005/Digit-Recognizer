"""A small drawing pad for Streamlit (plain HTML canvas, nothing extra to install).

digit_canvas() returns a (280, 280) float array (white ink = high values),
or None while the pad is empty.
"""
import base64
import io
import os

import numpy as np
import streamlit.components.v1 as components
from PIL import Image

_component = components.declare_component(
    "digit_canvas", path=os.path.join(os.path.dirname(__file__), "frontend"))


def digit_canvas(key="pad", brush=22):
    data_url = _component(brush=brush, key=key, default="")
    if not data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=float)
