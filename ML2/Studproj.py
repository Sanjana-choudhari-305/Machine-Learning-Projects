import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("StudentDataset.csv")

# Encode categorical columns
le = LabelEncoder()
data['Subject_Difficulty'] = le.fit_transform(data['Subject_Difficulty'])
data['Result'] = le.fit_transform(data['Result'])

# Features and Target
X = data[['Study_Hours', 'Attendance', 'Sleep_Hours', 'Previous_Marks', 'Subject_Difficulty']]
y = data['Result']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train models
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("📚 Personalized Study Planner")

# st.write("Enter your details below:")

# study_hours = st.slider("Study Hours per day", 0.0, 10.0, 2.0)
# attendance = st.slider("Attendance (%)", 0, 100, 70)
# sleep_hours = st.slider("Sleep Hours", 0.0, 10.0, 6.0)
# marks = st.slider("Previous Marks", 0, 100, 50)

# difficulty = st.selectbox("Subject Difficulty", ["Easy", "Medium", "Hard"])
st.write("Enter your details below:")

study_hours = st.number_input("Study Hours per day", 0.0, 12.0, 2.0, step=0.5)
attendance = st.number_input("Attendance (%)", 0, 100, 70)
sleep_hours = st.number_input("Sleep Hours", 0.0, 12.0, 6.0, step=0.5)
marks = st.number_input("Previous Marks(out of 100)", 0, 100, 50)

difficulty = st.selectbox("Subject Difficulty", ["Easy", "Medium", "Hard"])

# Manual mapping (safe)
mapping = {"Easy": 0, "Medium": 1, "Hard": 2}
difficulty_encoded = mapping[difficulty]

# Create DataFrame input
user_data = pd.DataFrame([{
    'Study_Hours': study_hours,
    'Attendance': attendance,
    'Sleep_Hours': sleep_hours,
    'Previous_Marks': marks,
    'Subject_Difficulty': difficulty_encoded
}])

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Generate Study Plan"):

    # Decision Tree
    dt_prediction = dt_model.predict(user_data)
    strength = "Weak" if dt_prediction[0] == 0 else "Strong"

    # Naive Bayes
    prob = nb_model.predict_proba(user_data)
    pass_prob = prob[0][1] * 100

    # KNN neighbors
    neighbors = knn_model.kneighbors(user_data, n_neighbors=3, return_distance=False)

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.subheader("📊 Results")

    st.write(f"**Performance Level:** {strength}")
    st.write(f"**Pass Probability:** {pass_prob:.2f}%")

    # Study Plan
    st.subheader("📅 Personalized Study Plan")

    if strength == "Weak":
        st.error("You need improvement ⚠")
        st.write("- Study 2-3 hours daily")
        st.write("- Focus on weak concepts")
        st.write("- Practice more problems")
    else:
        st.success("You are doing well ✅")
        st.write("- 1-2 hours revision")
        st.write("- Practice regularly")

    # Similar Students
    st.subheader("👥 Similar Students")

    for i in neighbors[0]:
        st.write(data.iloc[i][['Study_Hours', 'Attendance', 'Previous_Marks']])

    # Accuracy
    st.subheader("📈 Model Accuracy")
    st.write("Decision Tree:", dt_model.score(X_test, y_test))
    st.write("KNN:", knn_model.score(X_test, y_test))
    st.write("Naive Bayes:", nb_model.score(X_test, y_test))