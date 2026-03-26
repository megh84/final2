import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor


st.set_page_config(page_title="Tree Model Dashboard", layout="wide")
st.title("Tree Model Dashboard")
st.write("Upload a CSV file and train a Random Forest or XGBoost model.")


def detect_problem_type(series: pd.Series) -> str:
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "classification"
    if pd.api.types.is_categorical_dtype(series):
        return "classification"
    if pd.api.types.is_numeric_dtype(series):
        unique_count = series.nunique(dropna=True)
        if unique_count <= 10:
            return "classification"
    return "regression"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer):
    try:
        return preprocessor.get_feature_names_out()
    except Exception:
        return None


uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Info")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isna().sum().sum()))

    target_column = st.selectbox("Select target column", df.columns)

    feature_columns = [col for col in df.columns if col != target_column]
    if not feature_columns:
        st.error("Your dataset must have at least one feature column besides the target.")
        st.stop()

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    auto_problem_type = detect_problem_type(y)
    problem_type = st.radio(
        "Problem type",
        options=["classification", "regression"],
        index=0 if auto_problem_type == "classification" else 1,
    )

    st.sidebar.header("Model Settings")
    model_name = st.sidebar.selectbox("Choose model", ["Random Forest", "XGBoost"])
    test_size = st.sidebar.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    random_state = st.sidebar.number_input("Random state", min_value=0, value=42, step=1)
    n_estimators = st.sidebar.slider("Number of estimators", 50, 500, 200, 50)
    max_depth = st.sidebar.slider("Max depth", 2, 20, 6, 1)

    if model_name == "Random Forest":
        min_samples_split = st.sidebar.slider("Min samples split", 2, 20, 2, 1)
        min_samples_leaf = st.sidebar.slider("Min samples leaf", 1, 20, 1, 1)
    else:
        learning_rate = st.sidebar.slider("Learning rate", 0.01, 0.5, 0.1, 0.01)

    preprocessor = build_preprocessor(X)

    y_encoder = None
    y_for_model = y.copy()

    if problem_type == "classification":
        if not pd.api.types.is_numeric_dtype(y_for_model):
            y_encoder = LabelEncoder()
            y_for_model = pd.Series(y_encoder.fit_transform(y_for_model.astype(str)), index=y.index)

        n_classes = pd.Series(y_for_model).nunique()

        if model_name == "Random Forest":
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            if n_classes <= 2:
                model = XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    random_state=random_state,
                    eval_metric="logloss",
                    n_jobs=-1,
                )
            else:
                model = XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    random_state=random_state,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    num_class=int(n_classes),
                    n_jobs=-1,
                )
    else:
        y_for_model = pd.to_numeric(y_for_model, errors="coerce")
        valid_mask = y_for_model.notna()
        X = X.loc[valid_mask].copy()
        y_for_model = y_for_model.loc[valid_mask].copy()

        if model_name == "Random Forest":
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            model = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                n_jobs=-1,
            )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    if st.button("Train Model"):
        try:
            stratify_value = y_for_model if problem_type == "classification" else None

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y_for_model,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_value,
            )

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            st.subheader("Model Results")

            if problem_type == "classification":
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
                rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
                f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{acc:.4f}")
                c2.metric("Precision", f"{prec:.4f}")
                c3.metric("Recall", f"{rec:.4f}")
                c4.metric("F1 Score", f"{f1:.4f}")

                actual_display = y_test
                pred_display = pd.Series(y_pred, index=y_test.index)

                if y_encoder is not None:
                    actual_display = pd.Series(y_encoder.inverse_transform(y_test), index=y_test.index)
                    pred_display = pd.Series(y_encoder.inverse_transform(pd.Series(y_pred).astype(int)), index=y_test.index)

            else:
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)

                c1, c2, c3 = st.columns(3)
                c1.metric("MAE", f"{mae:.4f}")
                c2.metric("RMSE", f"{rmse:.4f}")
                c3.metric("R²", f"{r2:.4f}")

                actual_display = y_test
                pred_display = pd.Series(y_pred, index=y_test.index)

            st.subheader("Predictions")
            results_df = pd.DataFrame({
                "Actual": pd.Series(actual_display).reset_index(drop=True),
                "Predicted": pd.Series(pred_display).reset_index(drop=True),
            })
            st.dataframe(results_df.head(50))

            csv_buffer = io.StringIO()
            results_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="Download Predictions CSV",
                data=csv_buffer.getvalue(),
                file_name="predictions.csv",
                mime="text/csv",
            )

            st.subheader("Feature Importance")
            fitted_preprocessor = pipeline.named_steps["preprocessor"]
            fitted_model = pipeline.named_steps["model"]
            feature_names = get_feature_names(fitted_preprocessor)

            if hasattr(fitted_model, "feature_importances_"):
                importances = fitted_model.feature_importances_

                if feature_names is None or len(feature_names) != len(importances):
                    feature_names = [f"feature_{i}" for i in range(len(importances))]

                fi_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importances,
                }).sort_values("Importance", ascending=False).head(20)

                st.dataframe(fi_df)

                fig, ax = plt.subplots(figsize=(10, 6))
                ax.barh(fi_df["Feature"][::-1], fi_df["Importance"][::-1])
                ax.set_xlabel("Importance")
                ax.set_ylabel("Feature")
                ax.set_title("Top 20 Feature Importances")
                st.pyplot(fig)
            else:
                st.info("Feature importance is not available for this model.")

        except Exception as e:
            st.exception(e)
else:
    st.info("Please upload a CSV file to begin.")
