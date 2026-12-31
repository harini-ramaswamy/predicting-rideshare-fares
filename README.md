# predicting-rideshare-fares
This project applies the full machine learning workflow including feature engineering and
exploratory data analysis, regression, classification, clustering, and association rule mining.
This was applied on the Uber Ride Analytics dataset, a collection of 150,000 ride-booking
records from 2024. Two supervised targets are studied including Booking Value (a continuous
fare, treated as a multiple-linear-regression problem) and Booking Status (a five-class
categorical outcome, treated as a multiclass classification problem). Thirteen classifiers are
trained with grid-searched hyperparameters and compared against a majority-class baseline
using confusion matrices, precision, recall, specificity, F1, ROC/AUC, and stratified k-fold
cross-validation. A central and consistent finding emerges across every phase: the recorded
ride attributes are largely statistically independent of both targets and show mainly weaker
correlations. The regression achieves an R-squared near zero, no classifier meaningfully
exceeds the 62% majority-class baseline (all AUCs hover near 0.50), K-Means and DBSCAN
reveal no strong cluster structure, and Apriori returns a maximum lift near 1.0. Nearly all
features are uninformative, with the sole exception of day-of-week, which is a strong and
highly significant predictor of fare. The report emphasizes correct methodology, honest
interpretation, and the distinction between beating a random baseline and beating an
informed majority-class baseline.

CS 5805 Machine Learning - Final Term Project
Harini Ramaswamy
=====================================================

DATASET
-------
Uber Ride Analytics dataset (150,000 rows, 21 columns), 2024.
Source: Kaggle - Ola and Uber Ride Booking and Cancellation Data.

FOLDER STRUCTURE
----------------
project/
  data/Uber_Ride_Bookings.xlsx
  utils.py
  phase1_eda.py
  phase2_regression.py
  phase3_classification.py
  phase4_clustering.py
  output/figures/
  output/tables/
  output/models/

REQUIREMENTS
------------
Python 3.10+
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels mlxtend imbalanced-learn openpyxl joblib

HOW TO RUN (from inside the project/ folder)
--------------------------------------------
python phase1_eda.py
python phase2_regression.py
python phase3_classification.py
python phase4_clustering_association.py

All figures are written to output/figures/ and all tables to output/tables/. These are the exact figures and tables referenced in the report.

NOTES
-----
- Phase III and Phase IV support a fast test mode:
      QUICK_TEST=1 python phase3_classification.py
      QUICK_TEST=1 python phase4_clustering_association.py
  Run with the flag first to confirm the environment, then run normally (no flag) for the full results used in the report.

- Six target-leaking columns (cancellation/incomplete flags and reasons) are dropped before classification so reported accuracy reflects real prediction.
