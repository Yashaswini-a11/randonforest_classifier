import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page Configuration

st.set_page_config(
    page_title="Random Forest Classifier App",
    layout="wide"
)

st.title("Random Forest Classifier - Breast Cancer Prediction")

st.markdown("---")

# Load Dataset

data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)

df['Target'] = data.target

# Sidebar

st.sidebar.header("Navigation")

option = st.sidebar.selectbox(
    "Select Section",
    [
        "Dataset",
        "Visualization",
        "Model Training",
        "Prediction"
    ]
)

# Dataset Section

if option == "Dataset":

    st.subheader("Breast Cancer Dataset")

    st.dataframe(df.head())

    st.write("Shape of Dataset:", df.shape)

    st.write("Missing Values")

    st.write(df.isnull().sum())

    st.write("Statistical Summary")

    st.dataframe(df.describe())


# Visualization Section

elif option == "Visualization":

    st.subheader("Target Distribution")

    st.bar_chart(df['Target'].value_counts())

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12,10))

    sns.heatmap(df.corr(), cmap='coolwarm', ax=ax)

    st.pyplot(fig)


# Model Training Section

elif option == "Model Training":

    st.subheader("Random Forest Classifier Training")

    X = df.drop('Target', axis=1)

    y = df['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    st.write("Accuracy Score:", accuracy)

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig2, ax2 = plt.subplots(figsize=(6,5))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2)

    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")

    st.pyplot(fig2)

    st.subheader("Classification Report")

    report = classification_report(y_test, y_pred)

    st.text(report)


# Prediction Section

elif option == "Prediction":

    st.subheader("Predict Cancer Type")

    mean_radius = st.number_input("Mean Radius", value=14.0)
    mean_texture = st.number_input("Mean Texture", value=20.0)
    mean_perimeter = st.number_input("Mean Perimeter", value=90.0)
    mean_area = st.number_input("Mean Area", value=600.0)
    mean_smoothness = st.number_input("Mean Smoothness", value=0.1)
    mean_compactness = st.number_input("Mean Compactness", value=0.1)
    mean_concavity = st.number_input("Mean Concavity", value=0.1)
    mean_concave_points = st.number_input("Mean Concave Points", value=0.05)
    mean_symmetry = st.number_input("Mean Symmetry", value=0.2)
    mean_fractal_dimension = st.number_input("Mean Fractal Dimension", value=0.06)

    # Train Model

    X = df.drop('Target', axis=1)

    y = df['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    if st.button("Predict"):

        input_data = np.zeros((1, 30))

        input_data[0][0] = mean_radius
        input_data[0][1] = mean_texture
        input_data[0][2] = mean_perimeter
        input_data[0][3] = mean_area
        input_data[0][4] = mean_smoothness
        input_data[0][5] = mean_compactness
        input_data[0][6] = mean_concavity
        input_data[0][7] = mean_concave_points
        input_data[0][8] = mean_symmetry
        input_data[0][9] = mean_fractal_dimension

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.success("Prediction: Benign")
        else:
            st.error("Prediction: Malignant")