import pandas as pd
from sklearn.cluster import KMeans
import joblib

# Load dataset
data = pd.read_csv('data/customers.csv')
X = data[['AnnualIncome', 'SpendingScore']]

# Fit KMeans
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X)

# Save model
joblib.dump(kmeans, 'model/kmeans_model.pkl')
print("Model saved!")
