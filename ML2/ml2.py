import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# TITLE
# -------------------------------
st.title("🌍 Global Emission Analysis & Prediction System")

st.write("Clustering + Classification using K-Means, Naive Bayes & KNN")

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("yearly_full_release_long_format.csv")
    return df

df = load_data()

# -------------------------------
# DATA PREPROCESSING
# -------------------------------
df = df[['Area', 'Year', 'Value']].dropna()

df = df.sort_values(by=['Area', 'Year'])
df['Prev_Value'] = df.groupby('Area')['Value'].shift(1)
df = df.dropna()

df['Change'] = df['Value'] - df['Prev_Value']
df['Label'] = df['Change'].apply(lambda x: 1 if x > 0 else 0)

# -------------------------------
# CLUSTERING (K-MEANS)
# -------------------------------
scaler = StandardScaler()
X_cluster = scaler.fit_transform(df[['Value', 'Prev_Value']])

kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_cluster)

# -------------------------------
# CLASSIFICATION DATA
# -------------------------------
X = df[['Value', 'Prev_Value', 'Cluster']]
y = df['Label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# MODELS
# -------------------------------
nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

# -------------------------------
# ACCURACY
# -------------------------------
nb_acc = accuracy_score(y_test, y_pred_nb)
knn_acc = accuracy_score(y_test, y_pred_knn)

st.subheader("📊 Model Accuracy")
st.write(f"Naive Bayes Accuracy: {nb_acc:.2f}")
st.write(f"KNN Accuracy: {knn_acc:.2f}")

# -------------------------------
# CLUSTER VISUALIZATION
# -------------------------------
st.subheader("📉 Clustering Visualization")

fig, ax = plt.subplots()
scatter = ax.scatter(df['Value'], df['Prev_Value'], c=df['Cluster'])
ax.set_xlabel("Value")
ax.set_ylabel("Previous Value")
ax.set_title("K-Means Clusters")
st.pyplot(fig)

# -------------------------------
# COUNTRY SELECTION
# -------------------------------
st.subheader("🔍 Predict for a Country")

countries = df['Area'].unique()
selected_country = st.selectbox("Select Country", countries)

country_data = df[df['Area'] == selected_country].sort_values(by='Year')

if len(country_data) >= 2:
    latest = country_data.iloc[-1]

    value = latest['Value']
    prev_value = latest['Prev_Value']
    cluster = latest['Cluster']

    st.write(f"Latest Value: {value}")
    st.write(f"Previous Value: {prev_value}")
    st.write(f"Cluster: {cluster}")

    sample = [[value, prev_value, cluster]]

    prediction = nb.predict(sample)[0]

    result = "📈 Increase" if prediction == 1 else "📉 Decrease"

    st.subheader("🔮 Prediction")
    st.success(result)

else:
    st.warning("Not enough data for this country")

# -------------------------------
# MANUAL INPUT
# -------------------------------
st.subheader("✍️ Manual Prediction")

input_value = st.number_input("Enter Current Value", value=1000.0)
input_prev = st.number_input("Enter Previous Value", value=900.0)
input_cluster = st.selectbox("Select Cluster", [0, 1, 2])

if st.button("Predict Manually"):
    sample = [[input_value, input_prev, input_cluster]]
    prediction = nb.predict(sample)[0]

    result = "📈 Increase" if prediction == 1 else "📉 Decrease"
    st.success(result)