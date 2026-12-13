# Credit Default Prediction — Home Credit (CISC 550 Final Project)

End-to-end classical machine learning project for CISC 550 Machine Learning (Mercy University, Fall 2026).
Goal: predict whether a loan applicant will have payment difficulties (`TARGET = 1`).

- Dataset: [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk) — main table `application_train.csv`
- Final report and slides (December 14, 2026): [`docs/report/`](docs/report/)

## Project structure

```
data/raw/            Original Kaggle files (not versioned)
data/processed/      Reserved; not used (features are computed inside the pipeline)
notebooks/           Analysis notebooks, run in order
src/                 Production code: data, features, preprocessing, training, evaluation, prediction
models/              Trained pipeline, threshold, segmenter and result cache (generated, not versioned)
reports/             Figures for the report and slides; test-set results (test_results.json)
app/                 Streamlit app
docs/                Project notes and decisions log
docs/report/         Final report (docx, pdf) and presentation slides (pptx)
```

## How the project is organized

Each stage is developed and explained step by step in a notebook. Once a stage is final, its logic is consolidated into a module in `src/`, and the notebook imports it to confirm both give the same result. The notebooks tell the end-to-end story; the `.py` modules are what runs in automation and deployment.

| Notebook | Module |
|---|---|
| 01_eda.ipynb | data.py |
| 02_preprocessing.ipynb | features.py, preprocessing.py |
| 03_modeling.ipynb | train.py |
| 04_pca_clustering.ipynb | clustering.py |
| 05_evaluation.ipynb | evaluate.py |
| app/ | predict.py |

## Notebooks

1. `01_eda.ipynb` — exploratory data analysis
2. `02_preprocessing.ipynb` — cleaning, anomalies, feature engineering, pipeline
3. `03_modeling.ipynb` — logistic regression, SVM, decision tree, ensembles, tuning
4. `04_pca_clustering.ipynb` — PCA and K-means segmentation
5. `05_evaluation.ipynb` — final comparison, threshold selection, interpretation

`05_evaluation.ipynb` loads the final model saved by `python -m src.train`, so run that command before it (see [Running the pipeline](#running-the-pipeline)). The test set is used only in `05`.

## Setup

Tested with Python 3.13. `requirements.txt` lists the direct dependencies with pinned versions; `requirements-lock.txt` is the full `pip freeze` of the environment used for the results.

```bash
cd CISC550-home-credit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name cisc550 --display-name "CISC550 (venv)"
```

## Execution time

`03_modeling.ipynb` trains many models with 5-fold cross-validation (a first run without cache takes about 35 minutes on a recent laptop; the whole project, about 40). To keep re-runs fast, expensive results of `03` and `04` are cached in `models/cv_cache/` (not versioned). The cache key includes a hash of the preprocessing code in `src/`, so it is invalidated automatically when that code changes. Set `USE_CACHE = False` in the notebook, or delete the folder, to recompute everything.

## Running the pipeline

Run from the project root, in this order (each step uses the output of the previous ones):

```bash
python -m src.train       # cross-validate, train and save the final pipeline (models/model.joblib)
python -m src.evaluate    # choose the cost-based threshold, evaluate once on the test set
                          # (models/decision_threshold.json, reports/test_results.json)
python -m src.clustering  # fit the K-means segmenter used by the app (models/segmenter.joblib)
python -m src.predict     # optional: score a few test applicants from the command line
streamlit run app/app.py  # scoring app (needs the three steps above and the data in data/raw/)
```

The app picks applicants from the test set (never seen during training), shows the probability of default, the approve/reject decision, the applicant's segment and a SHAP explanation, and lets you change some fields ("what if") to see how the risk changes. A second tab summarizes the model's test-set results.

## Getting the data

1. Accept the competition rules on the Kaggle page (button "Join Competition").
2. Create an API token in Kaggle → Settings → API → "Create New Token" and place `kaggle.json` in `~/.kaggle/` (`chmod 600 ~/.kaggle/kaggle.json`).
3. Download and unzip:

```bash
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw
kaggle competitions download -c home-credit-default-risk -f HomeCredit_columns_description.csv -p data/raw
cd data/raw && unzip -o '*.zip' && cd ../..
```

Alternatively, download the two files manually from the Kaggle page into `data/raw/`.
