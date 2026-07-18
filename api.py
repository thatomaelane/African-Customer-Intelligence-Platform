# -------------------------------------------------------
# Financial Behaviour + Unsupervised Clustering API
# -------------------------------------------------------

from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from bertopic import BERTopic

# -------------------------------------------------------
# Load models
# -------------------------------------------------------
scaler = joblib.load("scaler.pkl")
ohe = joblib.load("ohe.pkl")
pca = joblib.load("pca.pkl")
kmeans = joblib.load("kmeans_model.pkl")
feature_columns = joblib.load("kmeans_features.pkl")
topic_model = BERTopic.load("topic_model")

analyzer = SentimentIntensityAnalyzer()

# -------------------------------------------------------
# FastAPI
# -------------------------------------------------------
app = FastAPI(
    title="Financial Behaviour + Unsupervised Clustering API",
    version="1.0"
)

# -------------------------------------------------------
# Input schema
# -------------------------------------------------------
class CustomerData(BaseModel):
    Monthly_Expenditure: float
    Credit_Score: float
    Loan_Amount: float
    Income_Level: str
    Spending_Category: str
    Saving_Behavior: str
    Transaction_Channel: str
    Location: str
    Time_Of_Day: str
    Customer_Feedback: str

# -------------------------------------------------------
# Preprocessing
# -------------------------------------------------------
def preprocess(data: CustomerData):
    df = pd.DataFrame([data.dict()])

    num_cols = ['Monthly_Expenditure', 'Credit_Score', 'Loan_Amount']
    df[num_cols] = scaler.transform(df[num_cols])

    cat_cols = [
        'Income_Level', 'Spending_Category', 'Saving_Behavior',
        'Transaction_Channel', 'Location', 'Time_Of_Day'
    ]
    df_cat = pd.DataFrame(
        ohe.transform(df[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols)
    )

    df_num = df[num_cols].copy()
    df_num['Expenditure_to_Loan'] = (
        df['Monthly_Expenditure'] / (df['Loan_Amount'].abs() + 1)
    )

    sentiment = analyzer.polarity_scores(df['Customer_Feedback'][0])['compound']
    df_num['Sentiment_Score'] = sentiment

    topic, _ = topic_model.transform([df['Customer_Feedback'][0]])
    df_topic = pd.DataFrame({f"Topic_{topic[0]}": [1]})

    X = pd.concat([df_num, df_cat, df_topic], axis=1)

    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0

    X = X[feature_columns]
    X_reduced = pca.transform(X)

    return X_reduced, sentiment, int(topic[0])

# -------------------------------------------------------
# Endpoints
# -------------------------------------------------------
@app.get("/")
def root():
    return {"message": "Financial Behaviour + Unsupervised Clustering API running"}

@app.post("/predict")
def predict(data: CustomerData):
    X, sentiment, topic = preprocess(data)
    cluster = int(kmeans.predict(X)[0])

    return {
        "Cluster": cluster,
        "Sentiment_Score": sentiment,
        "Assigned_Topic": topic
    }
#uvicorn api:app --reload
#http://127.0.0.1:8000/docs
