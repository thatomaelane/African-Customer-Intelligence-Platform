import streamlit as st
import pandas as pd
import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from bertopic import BERTopic

# -------------------------------------------------------
# Page Config
# -------------------------------------------------------
st.set_page_config(
    page_title="Financial Behaviour Analysis",
    page_icon="🏦",
    layout="wide"
)

# -------------------------------------------------------
# Custom CSS – Banking UI
# -------------------------------------------------------
st.markdown("""
<style>
.main { background-color: #f5f7fa; }
.title { font-size: 36px; font-weight: 700; color: #0a2540; }
.subtitle { font-size: 18px; color: #425466; margin-bottom: 10px; }
.card {
    background-color: white;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.06);
    margin-bottom: 20px;
}
.metric {
    font-size: 28px;
    font-weight: bold;
    color: #0a2540;
}
.label {
    color: #6b7280;
    font-size: 14px;
}
.footer {
    color: #6b7280;
    font-size: 13px;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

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
# Header
# -------------------------------------------------------
st.markdown('<div class="title">🏦 Financial Behaviour Analysis Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Unsupervised Machine Learning + NLP Demo</div>', unsafe_allow_html=True)

st.markdown("""
**Developed by:**  
• **Thato Maelane** : *Data Scientist*  
• **Amarachi Florence** : *Data Analyst*

• **Philip Odiachi** : *Data Analyst*  
• **Mavis** : *Data Analyst*
""")

st.divider()

# -------------------------------------------------------
# Input Section
# -------------------------------------------------------
st.markdown("### Customer Financial Information")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        Monthly_Expenditure = st.number_input("Monthly Expenditure", 0.0, 100000.0, 5000.0)
        Credit_Score = st.number_input("Credit Score", 300.0, 850.0, 650.0)
        Loan_Amount = st.number_input("Loan Amount", 0.0, 500000.0, 20000.0)

    with col2:
        Income_Level = st.selectbox("Income Level", ["Low", "Medium", "High", "Unknown"])
        Spending_Category = st.selectbox("Spending Category", ["Essentials", "Luxury", "Mixed", "Unknown"])
        Saving_Behavior = st.selectbox("Saving Behavior", ["Regular", "Irregular", "None", "Unknown"])

    with col3:
        Transaction_Channel = st.selectbox("Transaction Channel", ["Mobile", "Card", "Cash", "Online", "Unknown"])
        Location = st.selectbox("Location", ["Urban", "Rural", "Unknown"])
        Time_Of_Day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night", "Unknown"])

    Customer_Feedback = st.text_area(
        "Customer Feedback",
        "I struggle to save but mobile banking helps me manage my expenses."
    )

    submitted = st.form_submit_button("🔍 Analyze Customer")

# -------------------------------------------------------
# Prediction
# -------------------------------------------------------
if submitted:
    df = pd.DataFrame([{
        "Monthly_Expenditure": Monthly_Expenditure,
        "Credit_Score": Credit_Score,
        "Loan_Amount": Loan_Amount,
        "Income_Level": Income_Level,
        "Spending_Category": Spending_Category,
        "Saving_Behavior": Saving_Behavior,
        "Transaction_Channel": Transaction_Channel,
        "Location": Location,
        "Time_Of_Day": Time_Of_Day,
        "Customer_Feedback": Customer_Feedback
    }])

    # Numeric
    num_cols = ["Monthly_Expenditure", "Credit_Score", "Loan_Amount"]
    df[num_cols] = scaler.transform(df[num_cols])

    # Categorical
    cat_cols = [
        "Income_Level", "Spending_Category", "Saving_Behavior",
        "Transaction_Channel", "Location", "Time_Of_Day"
    ]
    df_cat = pd.DataFrame(
        ohe.transform(df[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols)
    )

    # Numeric engineered
    df_num = df[num_cols].copy()
    df_num["Expenditure_to_Loan"] = df["Monthly_Expenditure"] / (df["Loan_Amount"].abs() + 1)

    # NLP
    sentiment = analyzer.polarity_scores(Customer_Feedback)["compound"]
    df_num["Sentiment_Score"] = sentiment

    topic, _ = topic_model.transform([Customer_Feedback])
    df_topic = pd.DataFrame({f"Topic_{topic[0]}": [1]})

    # Merge
    X = pd.concat([df_num, df_cat, df_topic], axis=1)

    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0

    X = X[feature_columns]
    X_reduced = pca.transform(X)
    cluster = int(kmeans.predict(X_reduced)[0])

    # -------------------------------------------------------
    # Results Section
    # -------------------------------------------------------
    st.divider()
    st.markdown("### Customer Analysis Complete")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f'<div class="card"><div class="label">Cluster</div><div class="metric">{cluster}</div></div>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f'<div class="card"><div class="label">Sentiment Score</div><div class="metric">{round(sentiment,3)}</div></div>',
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f'<div class="card"><div class="label">Topic ID</div><div class="metric">{int(topic[0])}</div></div>',
            unsafe_allow_html=True
        )

    # Interpretation
    st.markdown("### Business Interpretation")
    st.markdown(f"""
    <div class="card">
    • <b>Cluster {cluster}</b> represents customers with similar spending, saving, and channel usage behavior.<br><br>
    • A <b>positive sentiment score</b> indicates overall satisfaction with financial services.<br><br>
    • The topic classification suggests this feedback relates to <b>general user experience and financial management</b>.
    </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------------
# Footer
# -------------------------------------------------------
st.markdown("""
<div class="footer">
This demo showcases how unsupervised ML and NLP can power intelligent customer segmentation for banks and fintechs.
</div>
""", unsafe_allow_html=True)

#streamlit run app.py
