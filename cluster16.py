# Import libraries
#16. Perform clustering on unlabeled data to discover hidden patterns or natural groupings among data points, involving data preprocessing, feature scaling, model building, and cluster evaluation.
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# ----------------------------
# Step 1: Load Unlabeled Data
# ----------------------------
# Example dataset: Customer data (no labels)
data = pd.DataFrame({
    'Age': [22, 25, 47, 52, 46, 56, 23, 43, 36, 50, 33, 27, 49, 24, 41],
    'Annual_Income': [25000, 30000, 60000, 80000, 70000, 85000, 28000, 65000, 40000, 75000, 42000, 31000, 72000, 26000, 63000],
    'Spending_Score': [80, 75, 35, 25, 30, 20, 78, 40, 55, 28, 52, 70, 32, 76, 45]
})

print("Initial Unlabeled Data:\n", data.head())

# ----------------------------
# Step 2: Data Preprocessing & Feature Scaling
# ----------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# ----------------------------
# Step 3: Model Building (K-Means Clustering)
# ----------------------------
# Determine optimal number of clusters using Elbow Method
inertia = []
K = range(2, 8)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

# Plot Elbow Curve
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal Cluster Count')
plt.show()

# Select optimal number of clusters (based on elbow curve)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
clusters = kmeans.fit_predict(scaled_data)

# Add cluster labels to dataset
data['Cluster'] = clusters

# ----------------------------
# Step 4: Cluster Evaluation
# ----------------------------
silhouette_avg = silhouette_score(scaled_data, clusters)
print(f"\nSilhouette Score: {silhouette_avg:.3f} (Higher is better)")

# ----------------------------
# Step 5: Visualize Clusters
# ----------------------------
plt.scatter(data['Annual_Income'], data['Spending_Score'], c=data['Cluster'], cmap='plasma', s=100)
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Clusters Discovered by K-Means')
plt.show()

# ----------------------------
# Step 6: Display Clustered Data
# ----------------------------
print("\nClustered Data:\n", data)
