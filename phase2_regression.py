"""
=========================================================
Phase II: Regression Analysis
CS5805 Final Term Project
=========================================================
"""

from utils import *

import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def adjusted_r2(r2, n, p):
    return 1 - ((1 - r2) * (n - 1) / (n - p - 1))


def stepwise_selection(X, y):
    selected_features = []
    remaining_features = list(X.columns)

    best_adj_r2 = -999

    while remaining_features:
        scores = []

        for feature in remaining_features:
            features_to_test = selected_features + [feature]
            X_model = sm.add_constant(X[features_to_test])
            model = sm.OLS(y, X_model).fit()
            scores.append((model.rsquared_adj, feature))

        scores.sort(reverse=True)
        current_best_adj_r2, best_feature = scores[0]

        if current_best_adj_r2 > best_adj_r2:
            best_adj_r2 = current_best_adj_r2
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)
        else:
            break

    return selected_features


def run_phase2():

    print("\n" + "="*70)
    print("PHASE II: REGRESSION ANALYSIS")
    print("="*70)

    df = load_dataset()

    # Feature engineering
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["Weekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(int)

    df["Time"] = pd.to_datetime(df["Time"].astype(str), errors="coerce")
    df["Hour"] = df["Time"].dt.hour

    # Use only completed rows with valid Booking Value
    regression_df = df[df["Booking Value"].notna()].copy()

    target = "Booking Value"

    features = [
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

    regression_df = regression_df[features + [target]].dropna()

    X = regression_df[features]
    y = regression_df[target]

    # One-hot encode categorical variables
    X = pd.get_dummies(X, drop_first=True)

    # Convert booleans to integers if needed
    X = X.astype(float)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Statsmodels requires constant term
    X_train_sm = sm.add_constant(X_train)
    X_test_sm = sm.add_constant(X_test)

    # Multiple Linear Regression
    model = sm.OLS(y_train, X_train_sm).fit()

    print(model.summary())

    y_pred = model.predict(X_test_sm)

    r2 = r2_score(y_test, y_pred)
    adj_r2 = adjusted_r2(r2, len(y_test), X_test.shape[1])
    mse = mean_squared_error(y_test, y_pred)

    regression_results = pd.DataFrame({
        "Metric": [
            "R-squared",
            "Adjusted R-squared",
            "AIC",
            "BIC",
            "MSE",
            "F-statistic",
            "F-test p-value"
        ],
        "Value": [
            r2,
            adj_r2,
            model.aic,
            model.bic,
            mse,
            model.fvalue,
            model.f_pvalue
        ]
    })

    save_table(regression_results, "phase2_regression_metrics.csv")

    # Confidence intervals and t-tests
    coef_table = pd.DataFrame({
        "Feature": model.params.index,
        "Coefficient": model.params.values,
        "T-statistic": model.tvalues.values,
        "P-value": model.pvalues.values,
        "CI Lower": model.conf_int()[0].values,
        "CI Upper": model.conf_int()[1].values
    })

    save_table(coef_table, "phase2_regression_coefficients_ttests_confidence_intervals.csv")

    # Train, Test, and Predicted in ONE plot (rubric requirement)
    n_show = 150
    y_train_show = y_train.reset_index(drop=True).head(n_show)
    y_test_show = y_test.reset_index(drop=True).head(n_show)
    y_pred_show = pd.Series(y_pred).reset_index(drop=True).head(n_show)

    x_train = range(len(y_train_show))
    x_test = range(len(y_train_show), len(y_train_show) + len(y_test_show))

    plt.figure(figsize=(12, 6))
    plt.plot(x_train, y_train_show.values, label="Train (Actual)", color="steelblue")
    plt.plot(x_test, y_test_show.values, label="Test (Actual)", color="seagreen")
    plt.plot(x_test, y_pred_show.values, label="Test (Predicted)",
             color="darkorange", linestyle="--")
    plt.axvline(len(y_train_show), color="gray", linestyle=":",
                label="Train/Test split")
    plt.title("Booking Value: Train, Test, and Predicted")
    plt.xlabel("Sample Index")
    plt.ylabel("Booking Value")
    plt.legend()
    save_figure("phase2_train_test_predicted.png")
    plt.close()

    # Actual vs Predicted (test set)
    prediction_plot_df = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred.values
    }).reset_index(drop=True)

    sample_plot = prediction_plot_df.head(300)

    plt.figure(figsize=(12, 6))
    plt.plot(sample_plot["Actual"].values, label="Actual Booking Value")
    plt.plot(sample_plot["Predicted"].values, label="Predicted Booking Value")
    plt.title("Actual vs Predicted Booking Value")
    plt.xlabel("Test Sample Index")
    plt.ylabel("Booking Value")
    plt.legend()
    save_figure("phase2_actual_vs_predicted_booking_value.png")
    plt.close()

    # Residual plot
    residuals = y_test - y_pred

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_pred, y=residuals)
    plt.axhline(0, linestyle="--")
    plt.title("Regression Residual Plot")
    plt.xlabel("Predicted Booking Value")
    plt.ylabel("Residuals")
    save_figure("phase2_residual_plot.png")
    plt.close()

    # Stepwise regression
    print("\nRunning Stepwise Regression...")

    # Limit stepwise search to avoid excessive runtime
    stepwise_features = list(X.columns)

    selected_features = stepwise_selection(
        X_train[stepwise_features],
        y_train
    )

    print("\nSelected Stepwise Features:")
    print(selected_features)

    X_train_stepwise = sm.add_constant(X_train[selected_features])
    X_test_stepwise = sm.add_constant(X_test[selected_features])

    stepwise_model = sm.OLS(y_train, X_train_stepwise).fit()

    stepwise_pred = stepwise_model.predict(X_test_stepwise)

    stepwise_r2 = r2_score(y_test, stepwise_pred)
    stepwise_adj_r2 = adjusted_r2(
        stepwise_r2,
        len(y_test),
        len(selected_features)
    )
    stepwise_mse = mean_squared_error(y_test, stepwise_pred)

    stepwise_results = pd.DataFrame({
        "Metric": [
            "Stepwise R-squared",
            "Stepwise Adjusted R-squared",
            "Stepwise AIC",
            "Stepwise BIC",
            "Stepwise MSE"
        ],
        "Value": [
            stepwise_r2,
            stepwise_adj_r2,
            stepwise_model.aic,
            stepwise_model.bic,
            stepwise_mse
        ]
    })

    save_table(stepwise_results, "phase2_stepwise_regression_metrics.csv")

    selected_features_df = pd.DataFrame({
        "Selected Feature": selected_features
    })

    save_table(selected_features_df, "phase2_stepwise_selected_features.csv")

    print("\nPHASE II COMPLETE.")

    return regression_results


if __name__ == "__main__":
    run_phase2()