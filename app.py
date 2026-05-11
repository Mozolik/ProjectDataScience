import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Прогнозування відтоку клієнтів", layout="centered")
st.title("Прогнозування відтоку клієнтів телеком-компанії")

bundle = joblib.load("models/churn_model.pkl")
model = bundle["model"]
features = bundle["features"]

st.write("Введіть дані клієнта, щоб отримати ймовірність відтоку.")

values = {
    "is_tv_subscriber": st.selectbox("TV subscriber", [0, 1], index=1),
    "is_movie_package_subscriber": st.selectbox("Movie package subscriber", [0, 1], index=0),
    "subscription_age": st.number_input("Subscription age", min_value=0.0, value=5.0, step=0.1),
    "bill_avg": st.number_input("Average bill", min_value=0.0, value=20.0, step=1.0),
    "reamining_contract": st.number_input("Remaining contract", min_value=0.0, value=0.0, step=0.1),
    "service_failure_count": st.number_input("Service failure count", min_value=0, value=0, step=1),
    "download_avg": st.number_input("Download average", min_value=0.0, value=10.0, step=0.1),
    "upload_avg": st.number_input("Upload average", min_value=0.0, value=2.0, step=0.1),
    "download_over_limit": st.number_input("Download over limit", min_value=0, value=0, step=1),
}

if st.button("Розрахувати"):
    X = pd.DataFrame([values]).reindex(columns=features)
    probability = float(model.predict_proba(X)[0][1])
    st.metric("Ймовірність відтоку", f"{probability:.2%}")
    if probability >= 0.5:
        st.error("Клієнт має високу ймовірність відтоку")
    else:
        st.success("Клієнт має низьку ймовірність відтоку")
