import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Load Dataset (UCI Heart Disease dataset recommended)
@st.cache_data
def load_data():
    df = pd.read_csv("heart.csv")  # You can download from Kaggle/UCI
    return df

df = load_data()

# Features and Target
X = df.drop("target", axis=1)   # target = 1 (disease), 0 (no disease)
y = df["target"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
knn = KNeighborsClassifier(n_neighbors=5)
nb = GaussianNB()

knn.fit(X_train, y_train)
nb.fit(X_train, y_train)

# Sidebar input
st.sidebar.header("Enter Patient Details")

def user_input():
    age = st.sidebar.slider("Age", 20, 80, 40)
    sex = st.sidebar.selectbox("Sex (1=Male, 0=Female)", [1,0])
    cp = st.sidebar.slider("Chest Pain Type (0-3)", 0, 3, 1)
    trestbps = st.sidebar.slider("Resting BP", 90, 200, 120)
    chol = st.sidebar.slider("Cholesterol", 100, 400, 200)
    fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 (1=True, 0=False)", [1,0])
    restecg = st.sidebar.slider("Resting ECG (0-2)", 0, 2, 1)
    thalach = st.sidebar.slider("Max Heart Rate", 70, 220, 150)
    exang = st.sidebar.selectbox("Exercise Induced Angina (1=Yes, 0=No)", [1,0])
    oldpeak = st.sidebar.slider("ST Depression", 0.0, 6.0, 1.0)
    slope = st.sidebar.slider("Slope (0-2)", 0, 2, 1)
    ca = st.sidebar.slider("Number of Major Vessels (0-3)", 0, 3, 0)
    thal = st.sidebar.slider("Thal (0-3)", 0, 3, 1)

    data = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input()
input_scaled = scaler.transform(input_df)

# Predictions
knn_pred = knn.predict(input_scaled)[0]
nb_pred = nb.predict(input_scaled)[0]

st.subheader("Patient Data")
st.write(input_df)

st.subheader("Prediction Results")
st.write(f"**KNN Prediction:** {'Heart Disease' if knn_pred==1 else 'No Disease'}")
st.write(f"**Naive Bayes Prediction:** {'Heart Disease' if nb_pred==1 else 'No Disease'}")

# Accuracy
knn_acc = accuracy_score(y_test, knn.predict(X_test))
nb_acc = accuracy_score(y_test, nb.predict(X_test))

st.subheader("Model Accuracy on Test Data")
st.write(f"KNN Accuracy: {knn_acc:.2f}")
st.write(f"Naive Bayes Accuracy: {nb_acc:.2f}")
