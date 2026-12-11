# Digit Recognition Lab

Handwritten digit recognition (KNN, SVM, K-means) with an interactive Streamlit dashboard.

**Dataset:** Kaggle "Digit Recognizer" (MNIST) - `train.csv`, 42,000 images of 28x28 pixels
(https://www.kaggle.com/c/digit-recognizer). Put it at `data/train.csv` (not included).

## Run
```
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
The first run takes a little while (data loading + training); results are cached afterwards.

## Dashboard
| Page | What it shows |
|---|---|
| Overview | the project in one page + pipeline |
| Data | source, samples, class balance |
| Preprocessing | STATIC pipeline: impute -> scale 0-1 -> PCA 95% (fit on train only) |
| Models | DYNAMIC: pick any model in the sidebar -> Accuracy/Precision/Recall/F1, confusion matrix, compare all, cross-validation, grid search, errors, export |
| Clustering | K-means: choice of k (elbow/silhouette), clusters vs labels (ARI/NMI) |
| Predict | draw/upload a digit -> class + probability + cluster + nearest examples |

Light theme by default; Light/Dark buttons in the sidebar.

## Structure
```
app.py            entry point (pages + sidebar)
src/              data, preprocessing, models, evaluation, tuning, clustering, explain, charts
views/            one file per dashboard page
tests/            smoke test of every page
```

## Add a new algorithm (e.g. a model taught later)
1. In `src/models.py` write `def train_xxx(X, y, ...): return model`.
2. Add one entry to `CLASSIFIERS` (name, `train`, `params` widgets, `grid`).
3. Done - it appears in the sidebar, compared, cross-validated and usable in Predict.

## Own additions
Live drawing pad, nearest-example explanation, PCA map, hyper-parameter search, error gallery, model export, light/dark theme.
