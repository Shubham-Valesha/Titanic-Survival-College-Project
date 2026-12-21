# Titanic Survival Prediction — College Project

A machine-learning classification project: predict whether a passenger survived the Titanic using **logistic regression** on the classic Seaborn Titanic dataset.

![Python](https://img.shields.io/badge/Python-3-3776ab?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-f37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-f7931e?logo=scikitlearn&logoColor=white)

## Results

| Metric | Score |
| --- | --- |
| Accuracy | **~79.89%** |
| Precision (not survived / survived) | 0.82 / 0.77 |
| Recall (not survived / survived) | 0.85 / 0.73 |
| F1-score (not survived / survived) | 0.83 / 0.75 |

## Approach

1. **Load data** — `sns.load_dataset("titanic")`, then keep `survived`, `pclass`, `sex`, `age`, `fare`.
2. **Clean** — fill missing `age` values with the mean; map `sex` to `0` (male) / `1` (female).
3. **Split** — features `X = [pclass, sex, age, fare]`, target `y = survived`; 80/20 train-test split with `random_state=42`.
4. **Train** — `LogisticRegression` on the training set.
5. **Evaluate** — accuracy, classification report, and confusion matrix.

## Notebooks

| Notebook | What's in it |
| --- | --- |
| `Titanic Survival Project/main.ipynb` | The compact version — train, predict, accuracy, classification report, confusion matrix |
| `Titanic Survival Project/m2ain.ipynb` | Extended version — same model plus feature-importance coefficients, side-by-side confusion-matrix and coefficient bar charts, and printed "key insights" |

## Run it

Requires Python 3 with:

```bash
pip install pandas numpy seaborn scikit-learn matplotlib jupyter
```

Then:

```bash
jupyter notebook
```

Open either notebook and run all cells. The dataset downloads automatically through Seaborn, so you'll need an internet connection the first time.

## Notes

- This is an introductory college project — only four features, no feature engineering or model comparison.
- Possible next steps: handle outliers, test other classifiers (random forest, SVM), tune hyperparameters, and cross-validate.
