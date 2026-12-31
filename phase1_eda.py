"""
=========================================================
Phase I: Feature Engineering & Exploratory Data Analysis
CS5805 Final Term Project
=========================================================
"""

from utils import *

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor


def run_phase1():

    print("\n" + "="*70)
    print("PHASE I: FEATURE ENGINEERING & EDA")
    print("="*70)

    # --------------------------------------------------
    # 1. Load Dataset
    # --------------------------------------------------

    df = load_dataset()

    print("\nFirst Five Rows:")
    print(df.head())

    print("\nDataset Information:")
    print(df.info())

    print("\nSummary Statistics:")
    print(df.describe(include="all"))

    # --------------------------------------------------
    # 2. Missing Values and Duplicates
    # --------------------------------------------------

    missing_table = df.isnull().sum().reset_index()
    missing_table.columns = ["Feature", "Missing Values"]
    save_table(missing_table, "phase1_missing_values.csv")

    duplicate_count = df.duplicated().sum()
    print(f"\nDuplicate Rows: {duplicate_count}")

    df = df.drop_duplicates()

    # --------------------------------------------------
    # 3. Feature Engineering
    # --------------------------------------------------

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["Weekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(int)

    df["Time"] = pd.to_datetime(df["Time"].astype(str), errors="coerce")
    df["Hour"] = df["Time"].dt.hour

    # --------------------------------------------------
    # 4. Basic EDA Plots
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=df,
        x="Booking Status",
        order=df["Booking Status"].value_counts().index
    )
    plt.title("Booking Status Distribution")
    plt.xlabel("Booking Status")
    plt.ylabel("Count")
    plt.xticks(rotation=30)
    save_figure("phase1_booking_status_distribution.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=df,
        x="Vehicle Type",
        order=df["Vehicle Type"].value_counts().index
    )
    plt.title("Vehicle Type Distribution")
    plt.xlabel("Vehicle Type")
    plt.ylabel("Count")
    plt.xticks(rotation=30)
    save_figure("phase1_vehicle_type_distribution.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(df["Booking Value"].dropna(), bins=40, kde=True)
    plt.title("Booking Value Distribution")
    plt.xlabel("Booking Value")
    plt.ylabel("Frequency")
    save_figure("phase1_booking_value_distribution.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(df["Ride Distance"].dropna(), bins=40, kde=True)
    plt.title("Ride Distance Distribution")
    plt.xlabel("Ride Distance")
    plt.ylabel("Frequency")
    save_figure("phase1_ride_distance_distribution.png")
    plt.close()

    # --------------------------------------------------
    # 5. Correlation and Covariance Heatmaps
    # --------------------------------------------------

    numeric_df = df.select_dtypes(include=np.number)

    corr_matrix = numeric_df.corr()
    cov_matrix = numeric_df.cov()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, cmap="coolwarm", annot=False)
    plt.title("Pearson Correlation Heatmap")
    save_figure("phase1_correlation_heatmap.png")
    plt.close()

    plt.figure(figsize=(12, 10))
    sns.heatmap(cov_matrix, cmap="viridis", annot=False)
    plt.title("Sample Covariance Matrix Heatmap")
    save_figure("phase1_covariance_heatmap.png")
    plt.close()

    corr_matrix.to_csv(f"{TABLE_PATH}/phase1_correlation_matrix.csv")
    cov_matrix.to_csv(f"{TABLE_PATH}/phase1_covariance_matrix.csv")

    # --------------------------------------------------
    # 6. Outlier Analysis Using IQR
    # --------------------------------------------------

    outlier_columns = [
        "Booking Value",
        "Ride Distance",
        "Avg VTAT",
        "Avg CTAT",
        "Driver Ratings",
        "Customer Rating"
    ]

    outlier_results = []

    for col in outlier_columns:
        clean_col = df[col].dropna()

        Q1 = clean_col.quantile(0.25)
        Q3 = clean_col.quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = clean_col[(clean_col < lower) | (clean_col > upper)]

        outlier_results.append({
            "Feature": col,
            "Lower Bound": lower,
            "Upper Bound": upper,
            "Outlier Count": len(outliers)
        })

    outlier_table = pd.DataFrame(outlier_results)
    save_table(outlier_table, "phase1_outlier_analysis.csv")

    # --------------------------------------------------
    # 7. Encoding Demonstration
    # --------------------------------------------------

    categorical_cols = [
        "Booking Status",
        "Vehicle Type",
        "Pickup Location",
        "Drop Location",
        "Payment Method",
        "DayOfWeek"
    ]

    encoding_demo = pd.get_dummies(
        df[categorical_cols],
        drop_first=True
    )

    print("\nOne-Hot Encoding Demo Shape:")
    print(encoding_demo.shape)

    encoding_summary = pd.DataFrame({
        "Original Categorical Features": categorical_cols,
        "Encoding Method": ["One-Hot Encoding with drop_first=True"] * len(categorical_cols)
    })

    save_table(encoding_summary, "phase1_encoding_summary.csv")

    # --------------------------------------------------
    # 8. Scaling Demonstration
    # --------------------------------------------------

    scaling_cols = [
        "Booking Value",
        "Ride Distance",
        "Avg VTAT",
        "Avg CTAT",
        "Driver Ratings",
        "Customer Rating",
        "Hour",
        "Month",
        "Weekend"
    ]

    scaling_df = df[scaling_cols].copy()

    for col in scaling_df.columns:
        scaling_df[col] = scaling_df[col].fillna(scaling_df[col].median())

    standard_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()

    standardized = standard_scaler.fit_transform(scaling_df)
    normalized = minmax_scaler.fit_transform(scaling_df)

    standardized_df = pd.DataFrame(standardized, columns=scaling_cols)
    normalized_df = pd.DataFrame(normalized, columns=scaling_cols)

    save_table(standardized_df.describe().reset_index(), "phase1_standardized_summary.csv")
    save_table(normalized_df.describe().reset_index(), "phase1_normalized_summary.csv")

    # --------------------------------------------------
    # 9. PCA Analysis
    # --------------------------------------------------

    pca = PCA()
    pca.fit(standardized_df)

    explained_variance = np.cumsum(pca.explained_variance_ratio_)

    plt.figure(figsize=(10, 6))
    plt.plot(
        range(1, len(explained_variance) + 1),
        explained_variance,
        marker="o"
    )
    plt.title("PCA Cumulative Explained Variance")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.grid(True)
    save_figure("phase1_pca_explained_variance.png")
    plt.close()

    pca_table = pd.DataFrame({
        "Component": range(1, len(pca.explained_variance_ratio_) + 1),
        "Explained Variance Ratio": pca.explained_variance_ratio_,
        "Cumulative Explained Variance": explained_variance
    })

    save_table(pca_table, "phase1_pca_table.csv")

    # --------------------------------------------------
    # 10. VIF Analysis
    # --------------------------------------------------

    vif_features = standardized_df.copy()

    vif_table = pd.DataFrame()
    vif_table["Feature"] = vif_features.columns
    vif_table["VIF"] = [
        variance_inflation_factor(vif_features.values, i)
        for i in range(vif_features.shape[1])
    ]

    vif_table = vif_table.sort_values("VIF", ascending=False)
    save_table(vif_table, "phase1_vif_table.csv")

    # --------------------------------------------------
    # 11. Random Forest Feature Importance
    # --------------------------------------------------

    rf_df = df.copy()

    rf_target = "Booking Value"

    rf_features = [
        "Ride Distance",
        "Avg VTAT",
        "Avg CTAT",
        "Driver Ratings",
        "Customer Rating",
        "Hour",
        "Month",
        "Weekend",
        "Vehicle Type",
        "Payment Method",
        "DayOfWeek"
    ]

    rf_df = rf_df[rf_features + [rf_target]].dropna()

    X_rf = pd.get_dummies(
        rf_df[rf_features],
        drop_first=True
    )

    y_rf = rf_df[rf_target]

    rf_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(X_rf, y_rf)

    feature_importance = pd.DataFrame({
        "Feature": X_rf.columns,
        "Importance": rf_model.feature_importances_
    }).sort_values("Importance", ascending=False)

    save_table(feature_importance, "phase1_random_forest_feature_importance.csv")

    plt.figure(figsize=(10, 8))
    sns.barplot(
        data=feature_importance.head(15),
        x="Importance",
        y="Feature"
    )
    plt.title("Top 15 Random Forest Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    save_figure("phase1_random_forest_feature_importance.png")
    plt.close()

    # --------------------------------------------------
    # 12. Class Balance Analysis
    # --------------------------------------------------

    balance_table = df["Booking Status"].value_counts().reset_index()
    balance_table.columns = ["Booking Status", "Count"]
    balance_table["Percentage"] = (
        balance_table["Count"] / balance_table["Count"].sum() * 100
    )

    save_table(balance_table, "phase1_class_balance.csv")

    print("\nClass Balance:")
    print(balance_table)

    # --------------------------------------------------
    # 12b. Imbalance handling method (rubric: how was it balanced?)
    # --------------------------------------------------
    # The target is imbalanced (majority class ~62%). The chosen method is cost-sensitive learning via class_weight="balanced", applied and measured in Phase III. 
    # SMOTE oversampling is demonstrated here on a subsample to show the balanced class counts it would produce.
    imbalance_ratio = balance_table["Count"].max() / balance_table["Count"].min()
    print(f"\nImbalance ratio (majority:minority) = {imbalance_ratio:.2f}")

    try:
        from imblearn.over_sampling import SMOTE
        from sklearn.preprocessing import LabelEncoder

        demo_cols = ["Ride Distance", "Avg VTAT", "Hour", "Month", "Weekend"]
        demo = df[demo_cols + ["Booking Status"]].dropna().copy()
        demo = demo.sample(min(20000, len(demo)), random_state=42)
        Xb = demo[demo_cols]
        yb = LabelEncoder().fit_transform(demo["Booking Status"])

        before = pd.Series(yb).value_counts().sort_index()
        Xr, yr = SMOTE(random_state=42).fit_resample(Xb, yb)
        after = pd.Series(yr).value_counts().sort_index()

        balance_method = pd.DataFrame({
            "Class (encoded)": before.index,
            "Count Before SMOTE": before.values,
            "Count After SMOTE": after.values,
        })
        save_table(balance_method, "phase1_balancing_smote_demo.csv")
        print("\nSMOTE balancing demonstration (before vs after):")
        print(balance_method)
    except Exception as e:
        print(f"SMOTE demo skipped ({e}). Chosen method: class_weight='balanced'.")

    # --------------------------------------------------
    # 13. Save Cleaned Dataset
    # --------------------------------------------------

    cleaned_path = f"{TABLE_PATH}/phase1_cleaned_dataset.csv"
    df.to_csv(cleaned_path, index=False)

    print("\nCleaned dataset saved to:")
    print(cleaned_path)

    print("\nPHASE I COMPLETE.")

    return df


if __name__ == "__main__":
    run_phase1()