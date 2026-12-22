# Digit Recognition Lab

Draw a digit, upload a photo or choose a test image. The Streamlit dashboard predicts the digit with KNN or SVM and shows which K-means cluster it belongs to.

[Project report (Word)](Digit_Recognition_Report.docx) · [Presentation (PDF)](Handwritten%20Digit%20Recognition%20%E2%80%93%20Team%20Recognizers.pdf) · [All screenshots](screenshots/)

[![Dashboard overview with the MNIST split, training settings and six project steps](screenshots/overview.png)](screenshots/overview.png)

## Run locally

1. Download `train.csv` from [Kaggle Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/data). Place it in `data/train.csv` inside the project folder.
2. Open a terminal in the folder that contains `app.py`. Create a virtual environment and start the app.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Streamlit caches the models during the session. To start the app again, run the last command for your system.

## Fast mode results

We split the 42,000 labelled images into 33,600 training images and 8,400 test images, preserving the class proportions. Fast mode uses 10,000 of the training images. PCA reduces 784 pixel values to 151 components and retains 95.02% of training variance.

| Classifier | Settings | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| SVM | RBF, C = 10 | **96.98%** | 96.95% | 96.94% | 96.94% |
| KNN | k = 3 | **95.19%** | 95.30% | 95.11% | 95.15% |

K-means grouped the images into 10 clusters without using labels. We named each cluster after its most frequent training digit. Those names matched **58.82%** of the test labels. On the training set, ARI was 0.362 and NMI was 0.493.

**Evaluation note.** The test images stay separate during training and tuning. The app fits the imputer and PCA before it splits the internal cross-validation folds, which can make the validation scores optimistic.

## Dashboard screenshots

Open **Predict** and draw a 7. In this example all three nearest neighbours voted for 7. K-means assigned it to C8, where 7 is the most frequent digit. The six examples beneath the drawing help explain the prediction.

[![A handwritten 7, the predicted label, its cluster and six similar training examples](screenshots/prediction.png)](screenshots/prediction.png)

Select a screenshot to view it at full size.

| Data and class examples | Missing pixels and median imputation |
|:---:|:---:|
| [![Handwritten examples and average images of all ten digits](screenshots/data.png)](screenshots/data.png) | [![An original 9, simulated missing pixels and the result of median imputation](screenshots/missing-pixels.png)](screenshots/missing-pixels.png) |
| **PCA and retained variance** | **KNN and SVM comparison** |
| [![Cumulative variance and principal components in Fast mode](screenshots/pca.png)](screenshots/pca.png) | [![Test metrics for both classifiers on the same 8,400 images](screenshots/model-comparison.png)](screenshots/model-comparison.png) |
| **KNN confusion matrix** | **SVM confusion matrix** |
| [![KNN predictions by true label with k set to 3](screenshots/knn-confusion-matrix.png)](screenshots/knn-confusion-matrix.png) | [![RBF SVM predictions by true label with C set to 10](screenshots/confusion-matrix.png)](screenshots/confusion-matrix.png) |
| **Choosing the number of clusters** | **Cluster profiles** |
| [![Elbow and silhouette plots for 2 through 15 clusters](screenshots/cluster-selection.png)](screenshots/cluster-selection.png) | [![Mean images, most common digits and purity for ten clusters](screenshots/cluster-profiles.png)](screenshots/cluster-profiles.png) |

## Additional features and bonus

- **Hyperparameter search.** Open **Models → Tuning and cross-validation** to compare neighbour counts, SVM kernels and C values with three-fold grid search.
- **Prediction explanations.** Open **Predict → Why this answer?** to see the six nearest training examples and the input on a two-dimensional PCA map.
- **Error analysis and export.** Open **Models → Errors and export** to inspect mistakes, download predictions as CSV or save a trained classifier with its preprocessor.
- **Interactive controls.** Adjust model settings, switch between light and dark themes and test a drawing or uploaded image.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Starts the Streamlit dashboard |
| `src/` | Loads data, preprocesses images, trains models, evaluates predictions and creates charts |
| `views/` | Provides the six dashboard pages and sidebar controls |
| `tests/` | Checks that each page runs |
| `screenshots/` | Contains the original dashboard captures |

## Add a classifier

1. Write a training function in `src/models.py` that returns a fitted classifier.
2. Register it in `CLASSIFIERS` with its training function, dashboard controls and parameter grid.
3. Open **Models** to compare it with the existing classifiers. Use **Predict** to try a new digit.
