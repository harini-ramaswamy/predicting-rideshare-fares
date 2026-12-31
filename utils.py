"""
=========================================================
CS5805 Machine Learning Final Term Project
Utility Functions
Harini Ramaswamy
=========================================================
"""

import os
import warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# File Paths

DATA_PATH = "data/Uber_Ride_Bookings.xlsx"

FIGURE_PATH = "output/figures"
TABLE_PATH = "output/tables"
MODEL_PATH = "output/models"

os.makedirs(FIGURE_PATH, exist_ok=True)
os.makedirs(TABLE_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# Plot Theme

sns.set_theme(style="whitegrid")


# Save Figure

def save_figure(name):

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_PATH, name),
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved Figure: {name}")

# Save Table

def save_table(df, filename):

    df.to_csv(
        os.path.join(TABLE_PATH, filename),
        index=False
    )

    print(f"Saved Table: {filename}")

# Load Dataset

def load_dataset():

    print("Current working directory:", os.getcwd())
    print("Looking for file at:", DATA_PATH)
    print("Does file exist?", os.path.exists(DATA_PATH))

    df = pd.read_excel(
        DATA_PATH,
        sheet_name="ncr_ride_bookings"
    )

    print("=" * 60)
    print("Dataset Loaded Successfully")
    print("=" * 60)
    print(df.shape)

    return df

# def load_dataset():

#     df = pd.read_excel(
#         DATA_PATH,
#         sheet_name="Uber_Ride_Bookings.xlsx"
#     )

#     print("=" * 60)
#     print("Dataset Loaded Successfully")
#     print("=" * 60)
#     print(df.shape)

#     return df