# -------------------------------------------------------
# CUSTOMER FINANCIAL BEHAVIOR – UNSUPERVISED ML + NLP
# -------------------------------------------------------

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from bertopic import BERTopic

# -------------------------------------------------------
# Loading the Dataset
# -------------------------------------------------------
df = pd.read_csv("finance_customer_behavior_dataset.csv")
print(f"Dataset loaded: {df.shape}")

# -------------------------------------------------------
# Data Cleaning
# -------------------------------------------------------
fill_cols = [
    'Saving_Behavior', 'Customer_Feedback', 'Transaction_Channel',
    'Time_Of_Day', 'Income_Level', 'Spending_Category', 'Location'
]
for col in fill_cols:
    df[col] = df[col].fillna('Unknown')

df['Credit_Score'] = df['Credit_Score'].fillna(df['Credit_Score'].median())
df['Loan_Amount'] = df['Loan_Amount'].fillna(df['Loan_Amount'].median())

numeric_cols = ['Monthly_Expenditure', 'Credit_Score', 'Loan_Amount']

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("Data cleaning complete")

# -------------------------------------------------------
# NLP – Sentiment
# -------------------------------------------------------
analyzer = SentimentIntensityAnalyzer()
df['Sentiment_Score'] = df['Customer_Feedback'].apply(
    lambda x: analyzer.polarity_scores(str(x))['compound']
)

# -------------------------------------------------------
# NLP – Topic Modeling (BERTopic)
# -------------------------------------------------------
documents = df['Customer_Feedback'].astype(str).tolist()
topic_model = BERTopic(verbose=True)
topics, _ = topic_model.fit_transform(documents)
df['Topic'] = topics

print("BERTopic topic modeling complete")

# -------------------------------------------------------
# Feature Engineering
# -------------------------------------------------------
df_numeric = df[numeric_cols].copy()
df_numeric['Expenditure_to_Loan'] = (
    df['Monthly_Expenditure'] / (df['Loan_Amount'].abs() + 1)
)

categorical_cols = [
    'Income_Level', 'Spending_Category', 'Saving_Behavior',
    'Transaction_Channel', 'Location', 'Time_Of_Day'
]

ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
df_cat = pd.DataFrame(
    ohe.fit_transform(df[categorical_cols]),
    columns=ohe.get_feature_names_out(categorical_cols),
    index=df.index
)

df_topics = pd.get_dummies(df['Topic'], prefix='Topic')
top_topics = df['Topic'].value_counts().head(5).index
df_topics = df_topics[[f"Topic_{t}" for t in top_topics if f"Topic_{t}" in df_topics.columns]]

X = pd.concat(
    [df_numeric, df_cat, df[['Sentiment_Score']], df_topics],
    axis=1
)

feature_columns = X.columns.tolist()
print(f"Final feature matrix: {X.shape}")

# -------------------------------------------------------
# PCA + KMeans
# -------------------------------------------------------
pca = PCA(n_components=min(20, X.shape[1]), random_state=42)
X_reduced = pca.fit_transform(X)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=50)
df['Cluster'] = kmeans.fit_predict(X_reduced)

score = silhouette_score(X_reduced, df['Cluster'])
print(f"Silhouette Score: {score:.4f}")
print(df['Cluster'].value_counts())

# -------------------------------------------------------
# SAVING EVERYTHING 
# -------------------------------------------------------
joblib.dump(scaler, "scaler.pkl")
joblib.dump(ohe, "ohe.pkl")
joblib.dump(pca, "pca.pkl")
joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(feature_columns, "kmeans_features.pkl")
topic_model.save("topic_model")

print("Models saved")

# -------------------------------------------------------
# Export data for Power BI
# -------------------------------------------------------

powerbi_df = df.copy()

# Reverse scaling for readability 
powerbi_df[['Monthly_Expenditure', 'Credit_Score', 'Loan_Amount']] = scaler.inverse_transform(
    powerbi_df[['Monthly_Expenditure', 'Credit_Score', 'Loan_Amount']]
)

# Saving the file
powerbi_df.to_csv("powerbi_customer_behavior.csv", index=False)

print("Power BI dataset exported successfully")
