"""Headless test of every page (python -m tests.test_app). Needs data/train.csv."""
import time

from streamlit.testing.v1 import AppTest

PAGES = ["overview", "data", "preprocessing", "models", "clustering", "predict"]


def run_page(page, **widgets):
    at = AppTest.from_file("../app.py", default_timeout=600)
    at.query_params["page"] = page
    at.run()
    for label, value in widgets.items():
        for w in list(at.sidebar.selectbox) + list(at.sidebar.radio):
            if w.label == label:
                w.set_value(value)
        at.run()
    return at


if __name__ == "__main__":
    bad = 0
    for page in PAGES:
        t0 = time.time()
        at = run_page(page)
        errs = [e.value[:300] for e in at.exception]
        bad += bool(errs)
        print(("OK " if not errs else "ERR"), page.ljust(14), f"{time.time() - t0:.0f}s", errs)
    print("failures:", bad)
