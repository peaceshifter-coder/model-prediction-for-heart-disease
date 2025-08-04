import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score

# Page title
st.title("🔬 Diabetes Prediction - Model Comparison App (4 Models)")

# Upload dataset
uploaded_file = st.file_uploader("Upload the Diabetes Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("📄 Data Preview")
    st.dataframe(df.head())

    st.subheader("🧹 Data Preprocessing")

    # Replace 0 with NaN in selected columns
    cols_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols_with_zero] = df[cols_with_zero].replace(0, np.nan)
    df[cols_with_zero] = df[cols_with_zero].fillna(df[cols_with_zero].median())

    st.write("✅ Missing values handled.")

    # Feature scaling
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Feature selection
    selector = SelectKBest(score_func=f_classif, k=6)
    X_selected = selector.fit_transform(X_scaled, y)
    selected_features = X.columns[selector.get_support(indices=True)]
    st.write("🔍 Selected Features:", list(selected_features))

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train and evaluate models
    models = {
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier()
    }

    model_scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        model_scores[name] = acc

    # Bar chart of model accuracies
    st.subheader("📊 Model Accuracy Comparison")
    fig, ax = plt.subplots()
    sns.barplot(x=list(model_scores.keys()), y=list(model_scores.values()), ax=ax, palette="Set2")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Model Accuracy (Higher is Better)")
    st.pyplot(fig)

    # Display best model
    best_model = max(model_scores, key=model_scores.get)
    st.success(f"✅ Best Model: **{best_model}** with Accuracy: **{model_scores[best_model]:.4f}**")

else:
    st.info("👆 Please upload the `diabetes.csv` dataset to begin.")
