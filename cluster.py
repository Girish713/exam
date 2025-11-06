# Import libraries 
import pandas as pd 
from sklearn.cluster import KMeans 
import matplotlib.pyplot as plt 
from sklearn.preprocessing import StandardScaler 
from sklearn.datasets import load_iris 
 
# Load dataset 
iris = load_iris() 
data = pd.DataFrame(iris.data, columns=iris.feature_names) 
 
# Standardize data 
scaler = StandardScaler() 
scaled_data = scaler.fit_transform(data) 
 
# Apply K-Means 
kmeans = KMeans(n_clusters=3, random_state=42) 
kmeans.fit(scaled_data) 
data['Cluster'] = kmeans.labels_ 
 
# Visualization 
plt.scatter(data.iloc[:, 0], data.iloc[:, 1], c=data['Cluster'], cmap='rainbow') 
plt.title("K-Means Clustering on Iris Dataset") 
plt.xlabel("Sepal Length (scaled)") 
plt.ylabel("Sepal Width (scaled)") 
plt.show() 
 
# Import necessary libraries 
from sklearn_extra.cluster import KMedoids 
 
# Apply K-Medoids 
kmedoids = KMedoids(n_clusters=3, random_state=42) 
kmedoids.fit(scaled_data) 
data['KMedoid_Cluster'] = kmedoids.labels_ 
 
# Visualization 
plt.scatter(data.iloc[:, 0], data.iloc[:, 1], c=data['KMedoid_Cluster'], cmap='plasma') 
plt.title("K-Medoids Clustering on Iris Dataset") 
plt.xlabel("Sepal Length (scaled)") 
plt.ylabel("Sepal Width (scaled)") 
plt.show() 
