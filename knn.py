from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score 
import matplotlib.pyplot as plt 
 
# Load data 
iris = load_iris() 
X, y = iris.data, iris.target 
 
# Split 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) 
 
# Evaluate for different K values 
k_range = range(1, 21) 
accuracies = [] 
 
for k in k_range: 
    knn = KNeighborsClassifier(n_neighbors=k) 
    knn.fit(X_train, y_train) 
    y_pred = knn.predict(X_test) 
    acc = accuracy_score(y_test, y_pred) 
    accuracies.append(acc) 
 
# Plot accuracy vs K 
plt.plot(k_range, accuracies, marker='o') 
plt.title("K-NN Classification Accuracy vs K") 
plt.xlabel("Number of Neighbors (K)") 
plt.ylabel("Accuracy") 
plt.grid() 
plt.show() 
