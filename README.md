# Predicting Students' Dropout and Academic Success

A multi-class classification project that predicts whether a university student will **Graduate**, **Drop out**, or remain **Enrolled**.

Mid-term project for *Introduction to Data Science*, class DS67A, National Economics University (December 2025).

## Dataset

[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697) from the UCI Machine Learning Repository, by V. Realinho, M. Vieira Martins, J. Machado and L. Baptista (DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), licensed under CC BY 4.0).

- 4,424 students from a Portuguese higher education institution
- 36 features: demographics, socio-economic and macroeconomic factors, enrollment data, 1st and 2nd semester performance
- Target classes: Graduate 49.9%, Dropout 32.1%, Enrolled 18.0%

## Method

1. Exploratory data analysis (class distribution, grades, correlations)
2. 80/20 train/test split (`random_state=36`)
3. One-hot encoding of 18 categorical features and Min-Max scaling of 18 numerical features, fitted on the training set
4. Training and comparison of five models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, K-Nearest Neighbors
5. Experiments with SMOTE to address class imbalance
6. Feature importance analysis with Random Forest

## Results

Test set of 885 students, models trained on the original (non-SMOTE) training data:

| Model | Accuracy | F1 Dropout | F1 Enrolled | F1 Graduate |
|---|---|---|---|---|
| Gradient Boosting | 0.769 | 0.763 | 0.435 | 0.857 |
| Random Forest | 0.759 | 0.771 | 0.330 | 0.847 |
| XGBoost | 0.754 | 0.767 | 0.435 | 0.836 |
| Logistic Regression | 0.749 | 0.751 | 0.359 | 0.846 |
| K-Nearest Neighbors | 0.602 | 0.575 | 0.215 | 0.719 |

## Key findings

- Gradient Boosting achieved the highest accuracy.
- The **Enrolled** class is by far the hardest to predict for every model.
- Academic performance is the strongest signal: approved units and grades in both semesters rank highest in Random Forest feature importance.

## Limitations

- Data comes from a single institution, so results may not generalize.
- The models use 2nd semester results, so they cannot be used as a warning system at enrollment or after the 1st semester without retraining.
- No cross-validation or hyperparameter tuning was performed.

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com/).
2. Download the dataset from the link above and name the file `prj.csv` (semicolon-separated), or use the copy in this repository if included.
3. Run all cells and upload `prj.csv` when prompted.

Libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `tabulate`.
