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