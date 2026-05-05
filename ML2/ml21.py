# import pandas as pd
# import numpy as np
# import streamlit as st
# import matplotlib.pyplot as plt

# from sklearn.preprocessing import StandardScaler
# from sklearn.cluster import KMeans
# from sklearn.model_selection import train_test_split
# from sklearn.naive_bayes import GaussianNB
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.metrics import accuracy_score

# st.title("🌍 Multi-Parameter Energy Prediction System")

# # -------------------------------
# # LOAD DATA
# # -------------------------------
# @st.cache_data
# def load_data():
#     df = pd.read_csv("yearly_full_release_long_format.csv")
#     return df

# df = load_data()

# # -------------------------------
# # SELECT PARAMETER
# # -------------------------------
# st.subheader("⚡ Select Energy Parameter")

# parameters = df['Variable'].unique()   # or 'Element' if your dataset uses that
# selected_param = st.selectbox("Select Parameter", parameters)

# # Filter dataset
# df_param = df[df['Variable'] == selected_param]

# # -------------------------------
# # PREPROCESSING
# # -------------------------------
# df_param = df_param[['Area', 'Year', 'Value']].dropna()
# df_param = df_param.sort_values(by=['Area', 'Year'])

# df_param['Prev_Value'] = df_param.groupby('Area')['Value'].shift(1)
# df_param = df_param.dropna()

# df_param['Change'] = df_param['Value'] - df_param['Prev_Value']
# df_param['Label'] = df_param['Change'].apply(lambda x: 1 if x > 0 else 0)

# # -------------------------------
# # CLUSTERING
# # -------------------------------
# scaler = StandardScaler()
# X_cluster = scaler.fit_transform(df_param[['Value', 'Prev_Value']])

# kmeans = KMeans(n_clusters=3, random_state=42)
# df_param['Cluster'] = kmeans.fit_predict(X_cluster)

# # -------------------------------
# # CLASSIFICATION
# # -------------------------------
# X = df_param[['Value', 'Prev_Value', 'Cluster']]
# y = df_param['Label']

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# nb = GaussianNB()
# nb.fit(X_train, y_train)
# y_pred_nb = nb.predict(X_test)

# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(X_train, y_train)
# y_pred_knn = knn.predict(X_test)

# # Accuracy
# nb_acc = accuracy_score(y_test, y_pred_nb)
# knn_acc = accuracy_score(y_test, y_pred_knn)

# st.subheader("📊 Model Accuracy")
# st.write(f"Naive Bayes: {nb_acc:.2f}")
# st.write(f"KNN: {knn_acc:.2f}")

# # -------------------------------
# # COUNTRY SELECTION
# # -------------------------------
# st.subheader("🌍 Select Country")

# countries = df_param['Area'].unique()
# selected_country = st.selectbox("Select Country", countries)

# country_data = df_param[df_param['Area'] == selected_country].sort_values(by='Year')

# if len(country_data) >= 2:
#     latest = country_data.iloc[-1]

#     value = latest['Value']
#     prev_value = latest['Prev_Value']
#     cluster = latest['Cluster']

#     st.write(f"Current Value: {value}")
#     st.write(f"Previous Value: {prev_value}")
#     st.write(f"Cluster: {cluster}")

#     sample = [[value, prev_value, cluster]]
#     prediction = nb.predict(sample)[0]

#     result = "📈 Increase" if prediction == 1 else "📉 Decrease"

#     st.subheader("🔮 Prediction")
#     st.success(f"{selected_param}: {result}")

# else:
#     st.warning("Not enough data")

# # -------------------------------
# # VISUALIZATION
# # -------------------------------
# st.subheader("📉 Cluster Visualization")

# fig, ax = plt.subplots()
# ax.scatter(df_param['Value'], df_param['Prev_Value'], c=df_param['Cluster'])
# ax.set_xlabel("Value")
# ax.set_ylabel("Previous Value")
# ax.set_title(f"Clusters for {selected_param}")
# st.pyplot(fig)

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
from sklearn.utils import resample

# -------------------------------
# 1. PAGE CONFIG & TITLE
# -------------------------------
st.set_page_config(page_title="Energy Trend Predictor", layout="wide")
st.title("🌍 Multi-Parameter Energy Trend Prediction")

# -------------------------------
# 2. LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    # Ensure this filename matches your local file exactly
    return pd.read_csv("yearly_full_release_long_format.csv")

df = load_data()

# -------------------------------
# 3. PARAMETER SELECTION
# -------------------------------
st.subheader("⚡ Select Energy Parameter")
parameters = sorted(df['Variable'].dropna().unique())
selected_param = st.selectbox("Select Parameter", parameters)

# Filter for the parameter and clean data
df_param = df[df['Variable'] == selected_param].copy()
df_param = df_param[['Area', 'Year', 'Value']].sort_values(by=['Area', 'Year'])

# Calculate shift and change
df_param['Prev_Value'] = df_param.groupby('Area')['Value'].shift(1)
df_param = df_param.dropna(subset=['Value', 'Prev_Value'])

# Key Features: Percent Change and Raw Value
# Using a small epsilon to prevent division by zero
epsilon = 1e-5
df_param['Percent_Change'] = (df_param['Value'] - df_param['Prev_Value']) / (df_param['Prev_Value'] + epsilon)

# Label: 1 if it increased, 0 if it stayed same or decreased
df_param['Label'] = (df_param['Value'] > df_param['Prev_Value']).astype(int)

# -------------------------------
# 4. CLUSTERING & MODEL TRAINING
# -------------------------------
# We cluster based on the magnitude of energy usage
scaler_cluster = StandardScaler()
X_cluster = scaler_cluster.fit_transform(df_param[['Value', 'Prev_Value']])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_param['Cluster'] = kmeans.fit_predict(X_cluster)

# Define Features and Target
features = ['Percent_Change', 'Value', 'Cluster']
X = df_param[features]
y = df_param['Label']

# Split first to ensure no data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# BALANCE THE DATASET (Fixes the "Constant Decrease" issue)
train_df = pd.concat([X_train, y_train], axis=1)
df_majority = train_df[train_df.Label == 0]
df_minority = train_df[train_df.Label == 1]

if not df_minority.empty and not df_majority.empty:
    df_minority_upsampled = resample(df_minority, 
                                     replace=True, 
                                     n_samples=len(df_majority), 
                                     random_state=42)
    train_balanced = pd.concat([df_majority, df_minority_upsampled])
    X_train_final = train_balanced[features]
    y_train_final = train_balanced['Label']
else:
    X_train_final, y_train_final = X_train, y_train

# Scale the final training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_final)
X_test_scaled = scaler.transform(X_test)

# Models
knn = KNeighborsClassifier(n_neighbors=3) # Lower neighbors = more sensitive to trends
knn.fit(X_train_scaled, y_train_final)

nb = GaussianNB()
nb.fit(X_train_scaled, y_train_final)

# -------------------------------
# 5. MODEL ACCURACY UI
# -------------------------------
st.subheader("📊 Model Accuracy")
col1, col2 = st.columns(2)
col1.metric("KNN Accuracy", f"{accuracy_score(y_test, knn.predict(X_test_scaled)):.2f}")
col2.metric("Naive Bayes Accuracy", f"{accuracy_score(y_test, nb.predict(X_test_scaled)):.2f}")

# -------------------------------
# 6. COUNTRY SELECTION (Fixed Session State)
# -------------------------------
st.subheader("🌍 Select Country")
countries = sorted(df_param['Area'].unique().tolist())

# Logic to keep the country selected when switching parameters
if 'selected_country' not in st.session_state:
    st.session_state.selected_country = countries[0]

if st.session_state.selected_country not in countries:
    default_idx = 0
else:
    default_idx = countries.index(st.session_state.selected_country)

selected_country = st.selectbox("Select Country", countries, index=default_idx)
st.session_state.selected_country = selected_country

# -------------------------------
# 7. PREDICTION & DISPLAY
# -------------------------------
country_data = df_param[df_param['Area'] == selected_country].sort_values(by='Year')

if not country_data.empty:
    latest = country_data.iloc[-1]
    
    # Visual Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Current Value", f"{latest['Value']:.2f}")
    m2.metric("Previous Value", f"{latest['Prev_Value']:.2f}")
    m3.metric("Year", int(latest['Year']))

    # Predict using the model
    input_df = pd.DataFrame([[latest['Percent_Change'], latest['Value'], latest['Cluster']]], columns=features)
    input_scaled = scaler.transform(input_df)
    
    prediction = knn.predict(input_scaled)[0]
    result_text = "📈 Increase" if prediction == 1 else "📉 Decrease"

    st.markdown("---")
    st.subheader(f"Trend Prediction for {selected_param}")
    if prediction == 1:
        st.success(f"The model predicts an **{result_text}** for {selected_country}")
    else:
        st.error(f"The model predicts a **{result_text}** for {selected_country}")
    st.markdown("---")
else:
    st.warning("Insufficient data for this country/parameter combination.")

# -------------------------------
# 8. VISUALIZATION
# -------------------------------
st.subheader("📉 Cluster Visualization")
fig, ax = plt.subplots(figsize=(10, 5))

# Plot all data for background context
scatter = ax.scatter(df_param['Value'], df_param['Prev_Value'], 
                     c=df_param['Cluster'], cmap='viridis', alpha=0.3)

# Highlight the selected country's latest data point
if not country_data.empty:
    ax.scatter(latest['Value'], latest['Prev_Value'], 
               color='red', marker='*', s=250, label=f"Current: {selected_country}")

ax.set_xlabel("Current Value")
ax.set_ylabel("Previous Value")
ax.set_title(f"Cluster Distribution for {selected_param}")
ax.legend()
plt.colorbar(scatter, label='Cluster Group')

st.pyplot(fig)