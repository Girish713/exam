#19.	Apply clustering algorithms to group unlabeled data into meaningful clusters and evaluate
#  clustering quality using parameters
# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt

# ----------------------------
# Step 1: Load Dataset (Unlabeled Data)
# ----------------------------
# Example: Customer dataset
data = pd.DataFrame({
    'Age': [22, 25, 47, 52, 46, 56, 23, 43, 36, 50, 33, 27, 49, 24, 41],
    'Annual_Income': [25000, 30000, 60000, 80000, 70000, 85000, 28000, 65000, 40000, 75000, 42000, 31000, 72000, 26000, 63000],
    'Spending_Score': [80, 75, 35, 25, 30, 20, 78, 40, 55, 28, 52, 70, 32, 76, 45]
})

print("Initial Data:\n", data.head())

# ----------------------------
# Step 2: Data Preprocessing
# ----------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# ----------------------------
# Step 3: K-Means Clustering
# ----------------------------
# Determine optimal number of clusters using Elbow Method
inertia = []
K = range(2, 8)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

# Plot the Elbow Curve
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.show()

# Choose optimal number of clusters (from elbow curve)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
kmeans_labels = kmeans.fit_predict(scaled_data)
data['KMeans_Cluster'] = kmeans_labels

# ----------------------------
# Step 4: DBSCAN Clustering
# ----------------------------
dbscan = DBSCAN(eps=1.2, min_samples=3)
dbscan_labels = dbscan.fit_predict(scaled_data)
data['DBSCAN_Cluster'] = dbscan_labels

# ----------------------------
# Step 5: Cluster Evaluation
# ----------------------------
def evaluate_clustering(X, labels, model_name):
    # Ignore noise points (-1) for DBSCAN
    if len(set(labels)) > 1 and len(set(labels)) != 1:
        silhouette = silhouette_score(X, labels)
        db_index = davies_bouldin_score(X, labels)
        print(f"\n=== {model_name} ===")
        print(f"Number of clusters: {len(set(labels)) - (1 if -1 in labels else 0)}")
        print(f"Silhouette Score: {silhouette:.3f}")
        print(f"Davies-Bouldin Index: {db_index:.3f}")
    else:
        print(f"\n=== {model_name} ===")
        print("Clustering not meaningful (only one cluster found).")

evaluate_clustering(scaled_data, kmeans_labels, "K-Means Clustering")
evaluate_clustering(scaled_data, dbscan_labels, "DBSCAN Clustering")

# ----------------------------
# Step 6: Visualize Clusters (K-Means)
# ----------------------------
plt.scatter(data['Annual_Income'], data['Spending_Score'], c=data['KMeans_Cluster'], cmap='plasma', s=100)
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('K-Means Clusters')
plt.show()

# ----------------------------
# Step 7: Display Final Data
# ----------------------------
print("\nClustered Data with Labels:\n", data)
