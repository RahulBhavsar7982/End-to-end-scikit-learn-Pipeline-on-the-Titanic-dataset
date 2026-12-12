# Titanic Survival Prediction with Scikit-Learn Pipelines

An end-to-end machine learning project that builds a **complete scikit-learn `Pipeline`** on the Titanic dataset: imputation, encoding, scaling, feature selection and a Decision Tree model chained together, then **exported with pickle and reused to predict** on new passenger data.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## Overview

Instead of transforming the data step by step by hand, this project packs the whole workflow into a single `Pipeline` object. That makes the code cleaner, avoids data leakage, works directly with cross-validation, and lets you save and reload the entire workflow as one file.

## Project Workflow

```
Raw data
   │
   ▼
1. Impute missing values       Age (mean), Embarked (most frequent)
   │
   ▼
2. One-Hot Encode              Sex, Embarked
   │
   ▼
3. Scale features              MinMaxScaler
   │
   ▼
4. Select best features        SelectKBest (chi-square, k=8)
   │
   ▼
5. Train model                 DecisionTreeClassifier
```

## Notebooks

| Notebook | Purpose |
| -------- | ------- |
| `titanic-using-pipeline.ipynb` | Builds, trains, evaluates and exports the pipeline |
| `predict-using-pipeline.ipynb` | Loads the saved pipeline and predicts on a new passenger |

## What the Training Notebook Covers

1. **Data preparation:** dropping non-useful columns (`PassengerId`, `Name`, `Ticket`, `Cabin`).
2. **Train/test split:** 80/20 split with `random_state=42`.
3. **Building the transformers** with `ColumnTransformer`:
   - Missing value imputation (`SimpleImputer`)
   - One-Hot Encoding (`OneHotEncoder` with `handle_unknown='ignore'`)
   - Scaling (`MinMaxScaler`)
4. **Feature selection** with `SelectKBest` and the chi-square test.
5. **Model training** with `DecisionTreeClassifier`.
6. **`Pipeline` vs `make_pipeline`:** the same pipeline written with named steps and without.
7. **Exploring the pipeline:** `named_steps` and a visual diagram using `set_config(display='diagram')`.
8. **Evaluation:** accuracy score on the test set and 5-fold cross-validation with `cross_val_score`.
9. **Exporting the pipeline** to `pipe.pkl` with `pickle`.

## What the Prediction Notebook Covers

Loads `pipe.pkl` and predicts for a new passenger. The input is raw data in the original column order:

```python
# Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
test_input = np.array([2, 'male', 31.0, 0, 0, 10.5, 'S'], dtype=object).reshape(1, 7)
pipe.predict(test_input)   # -> array([0])  (did not survive)
```

Because the whole workflow is inside the pipeline, no manual preprocessing is needed at prediction time.

## Results

Fill this in with the numbers from your own run:

| Metric | Score |
| ------ | ----- |
| Test accuracy | _your result_ |
| 5-fold CV accuracy (mean) | _your result_ |

## Key Takeaways

- A `Pipeline` bundles preprocessing and the model into **one object**, so `fit` and `predict` handle every step automatically.
- Transformers are **fitted only on training data** inside the pipeline, which prevents data leakage, even during cross-validation.
- `make_pipeline` is a shorter alternative that names the steps automatically.
- Saving the whole pipeline with pickle means new data can go straight in as raw input.
- Column selection in `ColumnTransformer` depends on **column positions**, and the order of columns changes after each step, so always check the output between steps.

## Tech Stack

- Python
- NumPy
- Pandas
- scikit-learn
- Pickle

## Project Structure

```
.
├── titanic-using-pipeline.ipynb    # Build, train and export the pipeline
├── predict-using-pipeline.ipynb    # Load the pipeline and predict
├── train.csv                       # Titanic dataset (Kaggle)
├── pipe.pkl                        # Saved pipeline
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the dependencies**
   ```bash
   pip install numpy pandas scikit-learn jupyter
   ```

3. **Run the notebooks in order**
   ```bash
   jupyter notebook titanic-using-pipeline.ipynb   # creates pipe.pkl
   jupyter notebook predict-using-pipeline.ipynb   # uses pipe.pkl
   ```

> **Notes:**
> - Download `train.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/c/titanic/data) if you don't have it.
> - A pickle file only works with the **same scikit-learn version** it was created with, and you should only load pickle files from sources you trust.

## Dataset

The [Titanic dataset](https://www.kaggle.com/c/titanic) contains passenger details and whether each passenger survived.

| Column | Description |
| ------ | ----------- |
| `Pclass` | Ticket class (1, 2, 3) |
| `Sex` | Gender |
| `Age` | Age in years |
| `SibSp` | Siblings/spouses aboard |
| `Parch` | Parents/children aboard |
| `Fare` | Ticket fare |
| `Embarked` | Port of embarkation (C, Q, S) |
| `Survived` | Target: 1 = survived, 0 = did not survive |

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)

## Next Steps

- Tune hyperparameters with `GridSearchCV` on the whole pipeline
- Compare other models (Random Forest, Logistic Regression)
- Build a small Streamlit app that takes passenger details and shows the prediction

---

If you found this useful, consider giving the repo a star.
