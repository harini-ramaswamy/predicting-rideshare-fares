"""
=========================================================
Phase III: Classification Analysis
CS5805 Final Term Project
=========================================================

"""

from utils import *

import os
import time
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from sklearn.dummy import DummyClassifier
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (
    RandomForestClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.neural_network import MLPClassifier


RANDOM_STATE = 42
QUICK_TEST = os.environ.get("QUICK_TEST", "0") == "1"

# Global modeling sample. The full dataset (~150k rows) makes SVM/MLP/stacking impractically slow. 
# A stratified sample keeps the class ratios intact and, because the features carry little signal, does not change the conclusions.
MAX_ROWS_FOR_MODELING = 1500 if QUICK_TEST else 15000

# SVMs scale poorly (roughly O(n^2)); give them a smaller stratified train set so the three kernels finish in minutes rather than hours. 
# They are still evaluated on the same full test set as every other model, so comparison is fair.
SVM_MAX_TRAIN = 800 if QUICK_TEST else 5000

def safe_filename(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")


def prepare_classification_data():
    df = load_dataset()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["Weekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(int)

    df["Time"] = pd.to_datetime(df["Time"].astype(str), errors="coerce")
    df["Hour"] = df["Time"].dt.hour

    df = df[df["Booking Status"].notna()].copy()

    # These columns are populated only for particular outcomes and therefore LEAK the target. 
    # They must be removed before classification.
    leakage_columns = [
        "Cancelled Rides by Customer",
        "Reason for cancelling by Customer",
        "Cancelled Rides by Driver",
        "Driver Cancellation Reason",
        "Incomplete Rides",
        "Incomplete Rides Reason",
    ]

    identifier_columns = ["Booking ID", "Customer ID", "Date", "Time"]

    df = df.drop(columns=leakage_columns + identifier_columns, errors="ignore")

    target = "Booking Status"
    y = df[target]
    X = df.drop(columns=[target])

    numeric_cols = X.select_dtypes(include=np.number).columns
    categorical_cols = X.select_dtypes(exclude=np.number).columns

    for col in numeric_cols:
        X[col] = X[col].fillna(X[col].median())

    for col in categorical_cols:
        X[col] = X[col].fillna(X[col].mode()[0])

    # Reduce very high-cardinality location features to the top 20 + "Other".
    for col in ["Pickup Location", "Drop Location"]:
        if col in X.columns:
            top_categories = X[col].value_counts().head(20).index
            X[col] = np.where(X[col].isin(top_categories), X[col], "Other")

    X_encoded = pd.get_dummies(X, drop_first=True).astype(float)

    class_balance = y.value_counts().reset_index()
    class_balance.columns = ["Booking Status", "Count"]
    class_balance["Percentage"] = class_balance["Count"] / class_balance["Count"].sum() * 100
    save_table(class_balance, "phase3_class_balance_before_modeling.csv")

    if len(X_encoded) > MAX_ROWS_FOR_MODELING:
        sample_df = X_encoded.copy()
        sample_df[target] = y.values
        sample_df, _ = train_test_split(
            sample_df,
            train_size=MAX_ROWS_FOR_MODELING,
            stratify=sample_df[target],
            random_state=RANDOM_STATE,
        )
        y = sample_df[target]
        X_encoded = sample_df.drop(columns=[target])

    print("\nClassification Dataset Shape:")
    print(X_encoded.shape)
    print("\nClass Distribution Used for Modeling:")
    print(y.value_counts())

    save_table(pd.DataFrame({"Feature": X_encoded.columns}), "phase3_modeling_features.csv")

    return X_encoded, y


def calculate_specificity(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    values = []
    for i in range(len(labels)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        values.append(tn / (tn + fp) if (tn + fp) != 0 else 0)
    return float(np.mean(values))


def get_score_values(model, X_test):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X_test)
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        try:
            return model.decision_function(X_test)
        except Exception:
            pass
    return None


def plot_confusion(y_true, y_pred, labels, model_name):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=30)
    plt.yticks(rotation=0)
    save_figure(f"phase3_confusion_matrix_{safe_filename(model_name)}.png")
    plt.close()


def plot_multiclass_roc(y_test, y_scores, labels, model_name):
    if y_scores is None:
        print(f"ROC skipped for {model_name}: no score output available.")
        return np.nan

    y_bin = label_binarize(y_test, classes=labels)
    try:
        auc_value = roc_auc_score(y_bin, y_scores, average="macro", multi_class="ovr")
    except Exception:
        print(f"ROC/AUC could not be computed for {model_name}.")
        return np.nan

    plt.figure(figsize=(10, 7))
    for i, label in enumerate(labels):
        try:
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_scores[:, i])
            plt.plot(fpr, tpr, label=str(label))
        except Exception:
            continue
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
    plt.title(f"Multiclass ROC Curve (One-vs-Rest) - {model_name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=8)
    save_figure(f"phase3_roc_curve_{safe_filename(model_name)}.png")
    plt.close()
    return auc_value


def grid_search_model(estimator, param_grid, model_name, X_train, y_train):
    print("\n" + "=" * 70)
    print(f"Grid Search: {model_name}")
    print("=" * 70)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(estimator=estimator, param_grid=param_grid,
                        scoring="accuracy", cv=cv, n_jobs=-1)
    grid.fit(X_train, y_train)

    print(f"Best Parameters for {model_name}: {grid.best_params_}")
    print(f"Best CV Accuracy for {model_name}: {grid.best_score_:.4f}")

    params_df = pd.DataFrame([grid.best_params_])
    params_df["Best CV Accuracy"] = grid.best_score_
    save_table(params_df, f"phase3_best_params_{safe_filename(model_name)}.csv")
    return grid.best_estimator_


def evaluate_classifier(model, model_name, X_train, X_test, y_train, y_test, labels,
                        do_cv=True, already_fit=False):
    print("\n" + "-" * 70)
    print(f"Evaluating: {model_name}")
    print("-" * 70)

    start = time.time()
    if not already_fit:
        model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    specificity = calculate_specificity(y_test, y_pred, labels)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    plot_confusion(y_test, y_pred, labels, model_name)

    y_scores = get_score_values(model, X_test)
    auc_value = plot_multiclass_roc(y_test, y_scores, labels, model_name)

    if do_cv:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring="accuracy", n_jobs=-1)
        cv_mean, cv_std = cv_scores.mean(), cv_scores.std()
    else:
        cv_mean, cv_std = np.nan, np.nan

    elapsed = time.time() - start

    result = {
        "Classifier": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall/Sensitivity": recall,
        "Specificity": specificity,
        "F1 Score": f1,
        "AUC": auc_value,
        "Stratified K-Fold Mean Accuracy": cv_mean,
        "Stratified K-Fold Std": cv_std,
        "Runtime Seconds": round(elapsed, 2),
    }
    print(result)

    try:
        joblib.dump(model, f"{MODEL_PATH}/phase3_{safe_filename(model_name)}.joblib")
    except Exception as e:
        print(f"Could not pickle {model_name}: {e}")
    return result


def run_knn_elbow(X_train, y_train):
    print("\nRunning KNN Elbow Method...")
    k_values = list(range(1, 22, 2))
    scores = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for k in k_values:
        m = KNeighborsClassifier(n_neighbors=k)
        scores.append(cross_val_score(m, X_train, y_train, cv=cv,
                                      scoring="accuracy", n_jobs=-1).mean())
    elbow_df = pd.DataFrame({"K": k_values, "Cross Validation Accuracy": scores})
    save_table(elbow_df, "phase3_knn_elbow_table.csv")

    plt.figure(figsize=(10, 6))
    plt.plot(k_values, scores, marker="o")
    plt.title("KNN Elbow Method")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("Cross Validation Accuracy")
    plt.grid(True)
    save_figure("phase3_knn_elbow_method.png")
    plt.close()


def subsample(X, y, n):
    """Stratified subsample for SVM training."""
    if len(X) <= n:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y,
                                    random_state=RANDOM_STATE)
    return Xs, ys


def demonstrate_balancing(X_train, X_test, y_train, y_test, labels):
    """Show the effect of class-weight balancing on the imbalanced target.
    This answers the Phase I question: 'if imbalanced, how did you balance it?'
    """
    print("\n" + "=" * 70)
    print("CLASS-IMBALANCE DEMONSTRATION (unbalanced vs class_weight='balanced')")
    print("=" * 70)

    results = []
    unbalanced = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    results.append(evaluate_classifier(
        unbalanced, "Logistic Regression (Unbalanced)",
        X_train, X_test, y_train, y_test, labels, do_cv=False))

    balanced = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE,
                                  class_weight="balanced")
    results.append(evaluate_classifier(
        balanced, "Logistic Regression (Balanced)",
        X_train, X_test, y_train, y_test, labels, do_cv=False))

    tbl = pd.DataFrame(results)[
        ["Classifier", "Accuracy", "Recall/Sensitivity", "F1 Score"]]
    save_table(tbl, "phase3_balancing_effect.csv")
    print("\nBalancing effect (note: balancing raises minority recall, "
          "lowers overall accuracy):")
    print(tbl)
    return results


def run_phase3():
    print("\n" + "=" * 70)
    print("PHASE III: CLASSIFICATION ANALYSIS")
    print("=" * 70)
    if QUICK_TEST:
        print(">>> QUICK_TEST mode: tiny sample and reduced grids <<<")

    X, y = prepare_classification_data()
    labels = sorted(y.unique())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train),
                                  columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test),
                                 columns=X_test.columns, index=X_test.index)

    results = []

    # ---------------------------------------------------------------
    # 0. MAJORITY-CLASS BASELINE  (the reference every model must beat)
    # ---------------------------------------------------------------
    dummy = DummyClassifier(strategy="most_frequent")
    results.append(evaluate_classifier(
        dummy, "Majority Baseline (Dummy)",
        X_train_scaled, X_test_scaled, y_train, y_test, labels, do_cv=False))
    baseline_accuracy = results[0]["Accuracy"]
    print(f"\n>>> Majority-class baseline accuracy = {baseline_accuracy:.4f} "
          f"(every model below must beat this to be useful) <<<")

    # ---------------------------------------------------------------
    # 1. Logistic Regression
    # ---------------------------------------------------------------
    grid = {"C": [1]} if QUICK_TEST else {"C": [0.1, 1, 10], "solver": ["lbfgs"]}
    model = grid_search_model(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        grid, "Logistic Regression", X_train_scaled, y_train)
    results.append(evaluate_classifier(
        model, "Logistic Regression", X_train_scaled, X_test_scaled,
        y_train, y_test, labels))

    # ---------------------------------------------------------------
    # 1b. One-vs-All and One-vs-One (rubric requirement for multiclass)
    # ---------------------------------------------------------------
    base_lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    results.append(evaluate_classifier(
        OneVsRestClassifier(base_lr), "One-vs-All (Logistic Regression)",
        X_train_scaled, X_test_scaled, y_train, y_test, labels, do_cv=False))
    results.append(evaluate_classifier(
        OneVsOneClassifier(base_lr), "One-vs-One (Logistic Regression)",
        X_train_scaled, X_test_scaled, y_train, y_test, labels, do_cv=False))

    # ---------------------------------------------------------------
    # 2. LDA
    # ---------------------------------------------------------------
    model = grid_search_model(
        LinearDiscriminantAnalysis(),
        {"solver": ["svd", "lsqr"]},
        "Linear Discriminant Analysis", X_train_scaled, y_train)
    results.append(evaluate_classifier(
        model, "Linear Discriminant Analysis", X_train_scaled, X_test_scaled,
        y_train, y_test, labels))

    # ---------------------------------------------------------------
    # 3. Decision Tree  (cost-complexity pruning path + grid search)
    # ---------------------------------------------------------------
    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    path = base_tree.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas[path.ccp_alphas >= 0]
    if len(ccp_alphas) > 5:
        sampled_alphas = np.linspace(ccp_alphas.min(), ccp_alphas.max(), 5)
    else:
        sampled_alphas = ccp_alphas
    dt_grid = ({"max_depth": [5, None], "ccp_alpha": sampled_alphas}
               if QUICK_TEST else
               {"criterion": ["gini", "entropy"], "splitter": ["best"],
                "max_depth": [5, 10, 15, None], "min_samples_split": [2, 10],
                "max_features": [None, "sqrt"], "ccp_alpha": sampled_alphas})
    model = grid_search_model(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        dt_grid, "Decision Tree", X_train, y_train)
    results.append(evaluate_classifier(
        model, "Decision Tree", X_train, X_test, y_train, y_test, labels))

    # ---------------------------------------------------------------
    # 4. KNN  (elbow method + grid)
    # ---------------------------------------------------------------
    run_knn_elbow(X_train_scaled, y_train)
    knn_grid = ({"n_neighbors": [5, 11]} if QUICK_TEST else
                {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"],
                 "metric": ["euclidean", "manhattan"]})
    model = grid_search_model(
        KNeighborsClassifier(), knn_grid, "KNN", X_train_scaled, y_train)
    results.append(evaluate_classifier(
        model, "KNN", X_train_scaled, X_test_scaled, y_train, y_test, labels))

    # ---------------------------------------------------------------
    # 5. SVM (linear / poly / rbf) -- trained on a stratified subsample.
    # ---------------------------------------------------------------
    Xsvm_tr, ysvm_tr = subsample(X_train_scaled, y_train, SVM_MAX_TRAIN)
    print(f"\nSVM training on stratified subsample of {len(Xsvm_tr)} rows.")

    model = grid_search_model(
        SVC(kernel="linear", probability=False, random_state=RANDOM_STATE),
        {"C": [0.1, 1]}, "SVM Linear Kernel", Xsvm_tr, ysvm_tr)
    results.append(evaluate_classifier(
        model, "SVM Linear Kernel", Xsvm_tr, X_test_scaled, ysvm_tr, y_test, labels))

    poly_grid = ({"degree": [2]} if QUICK_TEST else
                 {"C": [0.1, 1], "degree": [2, 3], "gamma": ["scale"]})
    model = grid_search_model(
        SVC(kernel="poly", probability=False, random_state=RANDOM_STATE),
        poly_grid, "SVM Polynomial Kernel", Xsvm_tr, ysvm_tr)
    results.append(evaluate_classifier(
        model, "SVM Polynomial Kernel", Xsvm_tr, X_test_scaled, ysvm_tr, y_test, labels))

    model = grid_search_model(
        SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE),
        {"C": [0.1, 1], "gamma": ["scale", "auto"]},
        "SVM RBF Kernel", Xsvm_tr, ysvm_tr)
    results.append(evaluate_classifier(
        model, "SVM RBF Kernel", Xsvm_tr, X_test_scaled, ysvm_tr, y_test, labels))

    # ---------------------------------------------------------------
    # 6. Naive Bayes
    # ---------------------------------------------------------------
    model = grid_search_model(
        GaussianNB(), {"var_smoothing": [1e-9, 1e-8, 1e-7]},
        "Naive Bayes", X_train_scaled, y_train)
    results.append(evaluate_classifier(
        model, "Naive Bayes", X_train_scaled, X_test_scaled, y_train, y_test, labels))

    # ---------------------------------------------------------------
    # 7. Random Forest
    # ---------------------------------------------------------------
    rf_grid = ({"n_estimators": [100], "max_depth": [10, None]} if QUICK_TEST else
               {"n_estimators": [100, 200], "max_depth": [10, 20, None],
                "min_samples_split": [2, 10], "max_features": ["sqrt"]})
    model = grid_search_model(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        rf_grid, "Random Forest", X_train, y_train)
    results.append(evaluate_classifier(
        model, "Random Forest", X_train, X_test, y_train, y_test, labels))

    # ---------------------------------------------------------------
    # 8. Bagging / Boosting / Stacking
    # ---------------------------------------------------------------
    bag_grid = ({"n_estimators": [50]} if QUICK_TEST else
                {"n_estimators": [50, 100], "max_samples": [0.7, 1.0]})
    model = grid_search_model(
        BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                          random_state=RANDOM_STATE, n_jobs=-1),
        bag_grid, "Bagging Classifier", X_train, y_train)
    results.append(evaluate_classifier(
        model, "Bagging Classifier", X_train, X_test, y_train, y_test, labels))

    boost_grid = ({"n_estimators": [50]} if QUICK_TEST else
                  {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1],
                   "max_depth": [3]})
    model = grid_search_model(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        boost_grid, "Boosting Classifier", X_train, y_train)
    results.append(evaluate_classifier(
        model, "Boosting Classifier", X_train, X_test, y_train, y_test, labels))

    stacking_model = StackingClassifier(
        estimators=[
            ("dt", DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
            ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        n_jobs=-1)
    results.append(evaluate_classifier(
        stacking_model, "Stacking Classifier", X_train_scaled, X_test_scaled,
        y_train, y_test, labels, do_cv=False))

    # ---------------------------------------------------------------
    # 9. MLP Neural Network
    # ---------------------------------------------------------------
    mlp_grid = ({"hidden_layer_sizes": [(50,)]} if QUICK_TEST else
                {"hidden_layer_sizes": [(50,), (100,), (50, 50)],
                 "activation": ["relu"], "alpha": [0.0001, 0.001],
                 "learning_rate_init": [0.001]})
    model = grid_search_model(
        MLPClassifier(max_iter=300, random_state=RANDOM_STATE),
        mlp_grid, "Neural Network MLP", X_train_scaled, y_train)
    results.append(evaluate_classifier(
        model, "Neural Network MLP", X_train_scaled, X_test_scaled,
        y_train, y_test, labels))

    # ---------------------------------------------------------------
    # 10. Class-imbalance demonstration
    # ---------------------------------------------------------------
    results.extend(demonstrate_balancing(
        X_train_scaled, X_test_scaled, y_train, y_test, labels))

    # ---------------------------------------------------------------
    # Comparison + recommendation
    # ---------------------------------------------------------------
    comparison_df = pd.DataFrame(results)
    comparison_df["Accuracy Lift Over Baseline"] = (
        comparison_df["Accuracy"] - baseline_accuracy).round(4)
    comparison_df["Beats Baseline"] = np.where(
        comparison_df["Accuracy"] > baseline_accuracy + 0.005, "Yes", "No")
    comparison_df = comparison_df.sort_values("F1 Score", ascending=False)
    save_table(comparison_df, "phase3_classifier_comparison.csv")

    print("\nFinal Classifier Comparison (sorted by macro-F1):")
    print(comparison_df.to_string(index=False))

    # Recommend the model with the best macro-F1 among real classifiers
    # (excludes the dummy/OvA/OvO/balanced demo rows).
    core = comparison_df[~comparison_df["Classifier"].str.contains(
        "Baseline|One-vs|Unbalanced|Balanced", regex=True)]
    best = core.iloc[0]
    recommendation = pd.DataFrame({
        "Recommended Classifier": [best["Classifier"]],
        "Accuracy": [best["Accuracy"]],
        "Baseline Accuracy": [baseline_accuracy],
        "Accuracy Lift Over Baseline": [best["Accuracy"] - baseline_accuracy],
        "Precision": [best["Precision"]],
        "Recall/Sensitivity": [best["Recall/Sensitivity"]],
        "Specificity": [best["Specificity"]],
        "F1 Score": [best["F1 Score"]],
        "AUC": [best["AUC"]],
    })
    save_table(recommendation, "phase3_recommended_classifier.csv")
    print("\nRecommended Classifier (by macro-F1):")
    print(recommendation.to_string(index=False))
    print("\nPHASE III COMPLETE.")
    return comparison_df


if __name__ == "__main__":
    run_phase3()