"""
=========================================================
Phase IV: Clustering and Association Rule Mining
CS5805 Final Term Project
=========================================================

Set env var QUICK_TEST=1 for a fast smoke test on a tiny sample.
"""

from utils import *

import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.neighbors import NearestNeighbors

from mlxtend.frequent_patterns import apriori, association_rules

RANDOM_STATE = 42
QUICK_TEST = os.environ.get("QUICK_TEST", "0") == "1"

CLUSTER_SAMPLE = 1000 if QUICK_TEST else 8000     # rows used for clustering
SIL_SAMPLE = 500 if QUICK_TEST else 4000          # rows for silhouette (O(n^2))
K_RANGE = range(2, 6) if QUICK_TEST else range(2, 11)


# ---------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------
def prepare_data():
    df = load_dataset()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Time"] = pd.to_datetime(df["Time"].astype(str), errors="coerce")
    df["Hour"] = df["Time"].dt.hour
    df = df[df["Booking Status"].notna()].copy()
    return df


# ===============================================================
# PART A: K-MEANS
# ===============================================================
def run_kmeans(X_scaled):
    print("\n" + "=" * 70)
    print("K-MEANS / K-MEANS++ CLUSTERING")
    print("=" * 70)

    inertias, sil_scores = [], []

    # silhouette computed on a subsample for tractability
    if len(X_scaled) > SIL_SAMPLE:
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(len(X_scaled), SIL_SAMPLE, replace=False)
        X_sil = X_scaled[idx]
    else:
        X_sil = X_scaled

    for k in K_RANGE:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10,
                    random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_sil, km.predict(X_sil)))

    metrics = pd.DataFrame({
        "k": list(K_RANGE),
        "Within-Cluster Variation (Inertia)": inertias,
        "Silhouette Score": sil_scores,
    })
    save_table(metrics, "phase4_kmeans_metrics.csv")
    print(metrics.to_string(index=False))

    # Elbow (within-cluster variation) plot
    plt.figure(figsize=(10, 6))
    plt.plot(list(K_RANGE), inertias, marker="o")
    plt.title("K-Means Within-Cluster Variation (Elbow Method)")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Within-Cluster Variation (Inertia)")
    plt.grid(True)
    save_figure("phase4_kmeans_elbow.png")
    plt.close()

    # Silhouette-vs-k plot
    plt.figure(figsize=(10, 6))
    plt.plot(list(K_RANGE), sil_scores, marker="o", color="darkorange")
    plt.title("K-Means Silhouette Analysis")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Average Silhouette Score")
    plt.grid(True)
    save_figure("phase4_kmeans_silhouette.png")
    plt.close()

    best_k = int(metrics.loc[metrics["Silhouette Score"].idxmax(), "k"])
    print(f"\nBest k by silhouette: {best_k}")

    # Fit final model at best k
    km = KMeans(n_clusters=best_k, init="k-means++", n_init=10,
                random_state=RANDOM_STATE)
    final_labels = km.fit_predict(X_scaled)

    # Per-cluster silhouette plot at best k (on subsample)
    sil_vals = silhouette_samples(X_sil, km.predict(X_sil))
    y_lower = 10
    plt.figure(figsize=(10, 6))
    for i in range(best_k):
        vals = np.sort(sil_vals[km.predict(X_sil) == i])
        y_upper = y_lower + len(vals)
        plt.fill_betweenx(np.arange(y_lower, y_upper), 0, vals)
        plt.text(-0.05, y_lower + 0.5 * len(vals), str(i))
        y_lower = y_upper + 10
    plt.axvline(np.mean(sil_vals), color="red", linestyle="--",
                label="Average silhouette")
    plt.title(f"Per-Cluster Silhouette Plot (k={best_k})")
    plt.xlabel("Silhouette Coefficient")
    plt.ylabel("Cluster")
    plt.legend()
    save_figure("phase4_kmeans_silhouette_plot.png")
    plt.close()

    # PCA 2D visualization of clusters
    coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
    plt.figure(figsize=(10, 7))
    sc = plt.scatter(coords[:, 0], coords[:, 1], c=final_labels,
                     cmap="viridis", s=8, alpha=0.5)
    plt.title(f"K-Means Clusters in PCA Space (k={best_k})")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.colorbar(sc, label="Cluster")
    save_figure("phase4_kmeans_pca_clusters.png")
    plt.close()

    return best_k


# ===============================================================
# PART B: DBSCAN
# ===============================================================
def run_dbscan(X_scaled):
    print("\n" + "=" * 70)
    print("DBSCAN CLUSTERING")
    print("=" * 70)

    # sample for tractability (DBSCAN neighbor search is expensive)
    if len(X_scaled) > CLUSTER_SAMPLE:
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(len(X_scaled), CLUSTER_SAMPLE, replace=False)
        Xd = X_scaled[idx]
    else:
        Xd = X_scaled

    # k-distance plot to choose eps (k = 2*dim as a common heuristic)
    min_samples = 2 * Xd.shape[1]
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(Xd)
    distances, _ = nn.kneighbors(Xd)
    kdist = np.sort(distances[:, -1])

    plt.figure(figsize=(10, 6))
    plt.plot(kdist)
    plt.title(f"DBSCAN k-Distance Plot (k={min_samples})")
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"Distance to {min_samples}th nearest neighbor")
    plt.grid(True)
    save_figure("phase4_dbscan_kdistance.png")
    plt.close()

    # eps at the "knee": use the 90th percentile of the k-distance as a data-driven starting point (documented, reproducible choice).
    eps = float(np.percentile(kdist, 90))
    print(f"Chosen eps = {eps:.3f}, min_samples = {min_samples}")

    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(Xd)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    print(f"DBSCAN found {n_clusters} clusters and {n_noise} noise points "
          f"({100*n_noise/len(labels):.1f}% noise).")

    summary = pd.DataFrame({
        "Parameter": ["eps", "min_samples", "n_clusters", "n_noise_points",
                      "noise_fraction"],
        "Value": [round(eps, 3), min_samples, n_clusters, n_noise,
                  round(n_noise / len(labels), 3)],
    })
    save_table(summary, "phase4_dbscan_summary.csv")

    coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Xd)
    plt.figure(figsize=(10, 7))
    sc = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="plasma",
                     s=8, alpha=0.5)
    plt.title("DBSCAN Clusters in PCA Space (noise = -1)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.colorbar(sc, label="Cluster")
    save_figure("phase4_dbscan_pca_clusters.png")
    plt.close()

    return n_clusters, n_noise


# ===============================================================
# PART C: APRIORI ASSOCIATION RULE MINING
# ===============================================================
def run_apriori(df):
    print("\n" + "=" * 70)
    print("APRIORI ASSOCIATION RULE MINING")
    print("=" * 70)

    # Mine only rides with complete records. Otherwise the strongest "rules" are just co-missingness 
    # (Booking Value, Distance and Payment are absent together on non-completed rides)
    # a data-quality pattern, not a behavioral association.
    needed = ["Vehicle Type", "Payment Method", "Booking Status",
              "Booking Value", "Ride Distance", "Hour"]
    adf = df.dropna(subset=needed).copy()
    print(f"Rows used for association mining (complete records): {len(adf)}")

    trans = pd.DataFrame(index=adf.index)
    trans["Vehicle"] = adf["Vehicle Type"]
    trans["Payment"] = adf["Payment Method"]
    trans["Status"] = adf["Booking Status"]

    # bin numeric features into readable categories (tercile-based)
    def qbin(series, name):
        return pd.qcut(series, 3, labels=[f"{name}_Low", f"{name}_Med", f"{name}_High"])

    trans["Value"] = qbin(adf["Booking Value"], "Value")
    trans["Distance"] = qbin(adf["Ride Distance"], "Distance")

    # time-of-day bucket
    def part_of_day(h):
        if pd.isna(h):
            return "Time_NA"
        h = int(h)
        if 5 <= h < 12: return "Morning"
        if 12 <= h < 17: return "Afternoon"
        if 17 <= h < 21: return "Evening"
        return "Night"
    trans["TimeOfDay"] = adf["Hour"].apply(part_of_day)

    # one-hot into a boolean transaction matrix
    onehot = pd.get_dummies(trans.astype(str))
    print(f"Transaction matrix shape: {onehot.shape}")

    min_support = 0.05 if QUICK_TEST else 0.03
    freq = apriori(onehot, min_support=min_support, use_colnames=True)
    print(f"Frequent itemsets found: {len(freq)}")

    if len(freq) == 0:
        print("No frequent itemsets at this support level.")
        return

    rules = association_rules(freq, metric="confidence", min_threshold=0.3)
    rules = rules[rules["antecedents"].apply(len) <= 2]
    rules = rules.sort_values("lift", ascending=False)

    def fmt(s):
        return ", ".join(sorted(list(s)))
    out = rules.copy()
    out["antecedents"] = out["antecedents"].apply(fmt)
    out["consequents"] = out["consequents"].apply(fmt)
    out = out[["antecedents", "consequents", "support", "confidence", "lift"]].round(4)

    save_table(out.head(25), "phase4_association_rules_top25.csv")
    print("\nTop association rules by lift:")
    print(out.head(15).to_string(index=False))
    print(f"\nMax lift observed: {out['lift'].max():.3f}  "
          f"(lift near 1.0 => antecedent and consequent are independent)")


def run_phase4():
    print("\n" + "=" * 70)
    print("PHASE IV: CLUSTERING & ASSOCIATION RULE MINING")
    print("=" * 70)
    if QUICK_TEST:
        print(">>> QUICK_TEST mode <<<")

    df = prepare_data()

    numeric_features = ["Booking Value", "Ride Distance", "Avg VTAT", "Avg CTAT",
                        "Driver Ratings", "Customer Rating", "Hour"]
    cluster_df = df[numeric_features].dropna()
    print(f"\nRows available for clustering (complete numeric rows): {len(cluster_df)}")

    if len(cluster_df) > CLUSTER_SAMPLE:
        cluster_df = cluster_df.sample(CLUSTER_SAMPLE, random_state=RANDOM_STATE)

    X_scaled = StandardScaler().fit_transform(cluster_df)
    print(f"Clustering feature matrix: {X_scaled.shape}")

    best_k = run_kmeans(X_scaled)
    n_clusters, n_noise = run_dbscan(X_scaled)
    run_apriori(df)

    print("\nPHASE IV COMPLETE.")
    print(f"Summary: K-Means best k = {best_k}; "
          f"DBSCAN clusters = {n_clusters}, noise = {n_noise}.")


if __name__ == "__main__":
    run_phase4()