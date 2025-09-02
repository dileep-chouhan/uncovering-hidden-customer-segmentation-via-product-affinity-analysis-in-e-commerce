import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_customers = 500
num_products = 10
# Generate random customer IDs
customer_ids = np.arange(1, num_customers + 1)
# Generate random product IDs
product_ids = np.arange(1, num_products + 1)
# Generate random purchase data
purchases = []
for customer in customer_ids:
    num_purchases = np.random.randint(1, 6) # each customer buys 1-5 products
    for _ in range(num_purchases):
        product = np.random.choice(product_ids)
        purchases.append([customer, product])
# Create DataFrame
df_purchases = pd.DataFrame(purchases, columns=['CustomerID', 'ProductID'])
# --- 2. Data Analysis & Customer Segmentation ---
# Create a customer-product affinity matrix
customer_product_matrix = pd.crosstab(df_purchases['CustomerID'], df_purchases['ProductID'])
# Use k-means clustering for segmentation (example - you might explore other methods)
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, random_state=42) # Experiment with different numbers of clusters
customer_product_matrix['cluster'] = kmeans.fit_predict(customer_product_matrix)
# --- 3. Visualization ---
# Visualize clusters (example - consider other visualization methods depending on the data)
plt.figure(figsize=(10, 6))
sns.scatterplot(x=customer_product_matrix.iloc[:,0], y=customer_product_matrix.iloc[:,1], hue=customer_product_matrix['cluster'], palette='viridis')
plt.title('Customer Segmentation based on Product Affinity')
plt.xlabel('Product 1 Purchase Count')
plt.ylabel('Product 2 Purchase Count')
plt.grid(True)
plt.tight_layout()
output_filename = 'customer_segmentation.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
#Further analysis can be done here, for example:
# - Analyze the characteristics of each cluster (e.g., average purchase amount, preferred products)
# - Develop targeted marketing strategies based on the identified segments.
# - Use dimensionality reduction techniques (PCA) for better visualization if needed.
#Note: This is a simplified example.  Real-world datasets would require more robust cleaning, handling of missing values, and potentially more sophisticated clustering techniques.  The choice of visualization techniques should be tailored to the specific data and insights you want to convey.