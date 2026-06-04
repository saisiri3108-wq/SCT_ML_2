import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Read Dataset
df = pd.read_csv("Mall_Customers.csv")

# Features for Clustering
features = df.loc[:, ["Annual Income (k$)", "Spending Score (1-100)"]]

# Train K-Means Model
model = KMeans(n_clusters=5, random_state=1)
labels = model.fit_predict(features)

# Add Cluster Labels
df["Cluster"] = labels

# Customer Group Names
group_labels = [
    "Premium Customers",
    "Budget Shoppers",
    "Luxury Buyers",
    "Regular Customers",
    "High Potential"
]

df["Category"] = df["Cluster"].apply(lambda x: group_labels[x])

# Display Sample Records
print("\nCustomer Segments:")
print(df[["Annual Income (k$)",
          "Spending Score (1-100)",
          "Category"]].head())

# Plot Segmentation
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Scatter Plot
for cluster in range(5):
    subset = df[df["Cluster"] == cluster]

    ax[0].scatter(
        subset["Annual Income (k$)"],
        subset["Spending Score (1-100)"],
        label=group_labels[cluster]
    )

# Centroids
centroids = model.cluster_centers_

ax[0].scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=250,
    color="black",
    label="Centroids"
)

ax[0].set_title("Customer Segmentation")
ax[0].set_xlabel("Annual Income (k$)")
ax[0].set_ylabel("Spending Score (1-100)")
ax[0].legend(fontsize=8)

# Category Counts
category_count = df["Category"].value_counts()

ax[1].bar(
    category_count.index,
    category_count.values
)

ax[1].set_title("Customers per Category")
ax[1].set_xlabel("Category")
ax[1].set_ylabel("Count")
ax[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.show()