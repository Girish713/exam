#14.	Implement a clustering model using unsupervised learning techniques to group similar data instances, including preprocessing, feature scaling, cluster formation, and evaluation using suitable metrics.


# # Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# ----------------------------
# Step 1: Load Dataset
# ----------------------------
# Example dataset: Customer data for clustering
data = pd.DataFrame({
    'Age': [23, 45, 31, 35, 40, 22, 36, 50, 28, 42, 33, 48, 55, 25, 38],
    'Annual_Income': [25000, 60000, 35000, 40000, 50000, 20000, 45000, 80000, 30000, 52000, 37000, 75000, 90000, 27000, 43000],
    'Spending_Score': [77, 40, 60, 65, 50, 90, 55, 30, 80, 48, 70, 35, 20, 85, 58]
})

print("Initial Data:\n", data.head())

# ----------------------------
# Step 2: Data Preprocessing
# ----------------------------
# No missing values, so move to scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# ----------------------------
# Step 3: Cluster Formation using K-Means
# ----------------------------
# Find the optimal number of clusters using the Elbow Method
inertia = []
K = range(2, 8)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

# Plot Elbow Curve
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.show()

# Choose optimal cluster count (based on elbow curve)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
clusters = kmeans.fit_predict(scaled_data)

# Add cluster labels to dataset
data['Cluster'] = clusters

# ----------------------------
# Step 4: Evaluation using Silhouette Score
# ----------------------------
sil_score = silhouette_score(scaled_data, clusters)
print(f"\nSilhouette Score: {sil_score:.3f}")

# ----------------------------
# Step 5: Visualize Clusters
# ----------------------------
plt.scatter(data['Annual_Income'], data['Spending_Score'], c=data['Cluster'], cmap='viridis', s=100)
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Clusters (K-Means)')
plt.show()

# ----------------------------
# Step 6: Display Clustered Data
# ----------------------------
print("\nClustered Data:\n", data)
