# Adult Census Income — Who Earns More Than $50K?

A supervised machine learning project predicting whether an individual earns **more than \$50,000/year** or **\$50,000 or less**, using real 1994 U.S. Census demographic and work-related data. Built for a policy-research scenario comparing how five different classification algorithms perform on real, messy human data.

## Dataset

**Adult Census Income Dataset** — ~32,561 records from the 1994 U.S. Census.
Source: [`pooja2512/Adult-Census-Income`](https://github.com/pooja2512/Adult-Census-Income)

Features include age, workclass, education, marital status, occupation, relationship, race, sex, capital gain/loss, hours worked per week, and native country.

## Key Challenges Handled

- **Disguised missing values** — `"?"` strings in `workclass`, `occupation`, and `native.country` (not real `NaN`) were detected and imputed with the column mode.
- **`fnlwgt` dropped** — it's a Census sampling weight, not a personal attribute, and was excluded from the feature set.
- **Redundant feature removed** — the text `education` column was dropped in favor of the numeric `education.num`, which encodes the same information without duplicating it.
- **High cardinality reduced** — `native.country` (~40 values) was bucketed into the top 10 most frequent countries + `"Other"` to avoid a sparse, low-signal one-hot explosion.
- **Class imbalance** — only ~24% of records are `>50K`, so accuracy alone is reported but **not** used as the deciding metric; Precision, Recall, F1, and confusion matrices are used instead.
- **Mixed feature scales** — numeric features (e.g. `capital.gain` in the tens of thousands vs. `education.num` as a small integer) were standardized with `StandardScaler` so distance-based models (KNN, SVM) aren't distorted.

## Approach

1. Clean the raw data (missing values, irrelevant/redundant columns, high-cardinality categories)
2. Build a single shared preprocessing pipeline (`StandardScaler` + `OneHotEncoder` via `ColumnTransformer`) so every model trains on identically-prepared data
3. Train 5 algorithms on the same stratified train/test split:
   - Decision Tree
   - Random Forest
   - K-Nearest Neighbors (KNN)
   - Support Vector Machine (SVM)
   - Naive Bayes
4. Evaluate all models on the same test set using Accuracy, Precision, Recall, F1, and Confusion Matrix
5. Compare results and recommend a model with reasoning grounded in the evidence

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **KNN** | 0.8488 | 0.7132 | 0.6218 | **0.6644** |
| SVM | 0.8554 | 0.7557 | 0.5899 | 0.6626 |
| Decision Tree | 0.8561 | 0.7765 | 0.5651 | 0.6541 |
| Random Forest | 0.8443 | 0.7046 | 0.6084 | 0.6530 |
| Naive Bayes | 0.5913 | 0.3641 | 0.9343 | 0.5240 |

**KNN edges out the other models on F1-score**, in a near-tie with SVM, Decision Tree, and Random Forest. Naive Bayes trails significantly — its assumption that numeric features are roughly Gaussian per class breaks down badly for skewed features like `capital.gain`, driving recall up but precision and accuracy far down.

The near-tie among the top four models suggests that, once the data was properly cleaned and scaled, the choice of *algorithm* mattered less than the *preprocessing decisions* — fixing disguised missing values, dropping the non-predictive `fnlwgt` column, controlling `native.country`'s cardinality, and scaling numeric features consistently across all models.

## Repository Contents

```
├── adult_census_income_classification.ipynb   # Full analysis notebook
└── README.md
```

## Tech Stack

`Python` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn`

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook adult_census_income_classification.ipynb
```

The notebook loads the dataset directly from the source URL — no manual download needed.
