# -*- coding: utf-8 -*-
"""
Created on Fri Jul 31 14:36:26 2026

@author: syeda
"""

import pandas as pd
import numpy as np
import os
os.environ["OMP_NUM_THREADS"] = "1"
import matplotlib.pyplot as plt
import random as rd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


df=pd.read_csv(r"C:\Users\syeda\OneDrive\Desktop\customer_segmentation\store_customers.csv")

print(df.head(5))
print(df.dtypes)
print(df.columns)
print(df.shape)
print(df.isna().sum())
print(df.describe())

print(df["Gender"].unique())
df["Gender"]= df["Gender"].fillna("O")
df=pd.get_dummies(df,columns=["Gender"], dtype=int)

df["Age"].describe()
df['Age']= df["Age"].fillna(df["Age"].mean())
df['Annual Income (k$)']=df['Annual Income (k$)'].fillna(df['Annual Income (k$)'].mean())
df['Spending Score (1-100)']=df['Spending Score (1-100)'].fillna(df['Spending Score (1-100)'].median())


features= ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X=df[features]
scaler = StandardScaler()
X_scaled= scaler.fit_transform(X)

pd.DataFrame(X_scaled).describe()

#elbow
wcss=[]
for i in range(2,11):
    kmeans= KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(2,11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("Wcss")
plt.title("Elbow Methadology")
plt.show()

kmeans=KMeans(n_clusters=5, n_init=10, random_state=42)

labels=kmeans.fit_predict(X_scaled)
df["Cluster"]=labels


df.groupby('Cluster')[['Age',
                       'Annual Income (k$)',
                       'Spending Score (1-100)']].mean()

plt.figure(figsize=(8,6))


plt.scatter(
    X_scaled[:,1],
    X_scaled[:,2],
    c=labels,
    cmap='viridis',
    s=50
    )

plt.scatter(
    kmeans.cluster_centers_[:,1],
    kmeans.cluster_centers_[:,2],
    c='red',
    s=250,
    label="Centroids"
    )

plt.xlabel("Annual Income sclaed")
plt.ylabel("Spendings (scaled)")
plt.title("customer segment using k-means")
plt.legend()
plt.show()