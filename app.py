import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

st.set_page_config(page_title="FedEx Lost Package App", layout="wide")


@st.cache_data
def load_data():
    base_path = Path(__file__).resolve().parent
    file_path = base_path / "data" / "package_loss_synthetic.csv"
    df = pd.read_csv(file_path)
    return df


def engineer_features(df):
    df = df.copy()

    timestamp_cols = [col for col in df.columns if col.endswith("_ts")]
    for col in timestamp_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    if {"first_scan_ts", "order_ts"}.issubset(df.columns):
        df["order_to_first_scan_hrs"] = (
            (df["first_scan_ts"] - df["order_ts"]).dt.total_seconds() / 3600
        )

    if {"departure_ts", "origin_scan_ts"}.issubset(df.columns):
        df["origin_to_departure_hrs"] = (
            (df["departure_ts"] - df["origin_scan_ts"]).dt.total_seconds() / 3600
        )

    if {"station_scan_ts", "arrival_ts"}.issubset(df.columns):
        df["arrival_to_station_hrs"] = (
            (df["station_scan_ts"] - df["arrival_ts"]).dt.total_seconds() / 3600
        )

    df["special_exception_flag"] = df["exception_type"].isin(
        ["UNKNOWN", "SECURITY_REVIEW"]
    ).astype(int)

    df["congestion_gt_flag"] = (df["node_congestion_index"] > 0.75).astype(int)
    df["high_handoff_flag"] = (df["handoff_count"] >= 6).astype(int)
    df["low_address_quality_flag"] = (df["address_quality_score"] < 0.55).astype(int)
    df["scan_quality_lt_flag"] = (df["scan_quality_score"] < 0.70).astype(int)
    df["label_readability_lt_flag"] = (df["label_readability_score"] < 0.65).astype(int)
    df["load_not_verified_flag"] = (
        df["load_verification_status"] != "VERIFIED"
    ).astype(int)

    df["sort_loss_signal_flag"] = df["sort_result_code"].isin(
        ["NO_READ", "DAMAGED_LABEL"]
    ).astype(int)

    df["custody_gap_proxy"] = (
        0.35 * df["scan_quality_lt_flag"]
        + 0.35 * df["label_readability_lt_flag"]
        + 0.20 * df["load_not_verified_flag"]
        + 0.30 * df["sort_loss_signal_flag"]
    )

    return df


@st.cache_resource
def train_model(df):
    target_col = "lost_package_flag"
    feature_cols = [
        "misroute_flag",
        "dwell_minutes",
        "special_exception_flag",
        "congestion_gt_flag",
        "high_handoff_flag",
        "low_address_quality_flag",
        "custody_gap_proxy",
    ]

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    metrics = {
        "auc": roc_auc_score(y_test, y_prob),
        "avg_precision": average_precision_score(y_test, y_prob),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "cm": confusion_matrix(y_test, y_pred),
    }

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_[0]

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients
    })
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coefficient", ascending=False)

    return model, metrics, coef_df, feature_cols


st.title("FedEx Lost Package Risk Dashboard")

df_raw = load_data()
df = engineer_features(df_raw)
model, metrics, coef_df, feature_cols = train_model(df)

tab1, tab2, tab3 = st.tabs(["Executive Summary", "Analyst Dashboard", "Scoring"])

with tab1:
    st.subheader("Executive Summary")

    total_shipments = len(df)
    lost_packages = int(df["lost_package_flag"].sum())
    loss_rate = lost_packages / total_shipments if total_shipments else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Shipments", f"{total_shipments:,}")
    c2.metric("Lost Packages", f"{lost_packages:,}")
    c3.metric("Loss Rate", f"{loss_rate:.2%}")
    c4.metric("Model AUC", f"{metrics['auc']:.3f}")

    st.subheader("Top Risk Drivers")
    st.dataframe(coef_df.head(10), use_container_width=True)

    st.subheader("Recommended Actions")
    st.markdown("""
    - Reduce misroutes through stronger routing controls and barcode validation.
    - Reduce dwell time at nodes and tighten handoff SLAs.
    - Watch congestion at stressed facilities.
    - Improve address quality before package entry.
    - Improve scan quality, label readability, and load verification.
    """)

with tab2:
    st.subheader("Analyst Dashboard")
    st.dataframe(df.head(50), use_container_width=True)

    if "dwell_minutes" in df.columns:
        st.subheader("Dwell Minutes Distribution")
        fig, ax = plt.subplots()
        ax.hist(df["dwell_minutes"].dropna(), bins=30)
        ax.set_xlabel("Dwell Minutes")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    st.subheader("Model Metrics")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['precision']:.3f}")
    m3.metric("Recall", f"{metrics['recall']:.3f}")
    m4.metric("F1", f"{metrics['f1']:.3f}")
    m5.metric("Avg Precision", f"{metrics['avg_precision']:.3f}")

    st.subheader("Confusion Matrix")
    st.write(metrics["cm"])

with tab3:
    st.subheader("Score New Data")
    uploaded_file = st.file_uploader("Upload CSV to score", type=["csv"])

    if uploaded_file is not None:
        new_df = pd.read_csv(uploaded_file)
        new_df = engineer_features(new_df)

        missing_cols = [col for col in feature_cols if col not in new_df.columns]
        if missing_cols:
            st.error(f"Missing required columns after feature engineering: {missing_cols}")
        else:
            X_new = new_df[feature_cols].copy()
            new_df["predicted_loss_probability"] = model.predict_proba(X_new)[:, 1]
            new_df["predicted_loss_flag"] = (
                new_df["predicted_loss_probability"] >= 0.50
            ).astype(int)

            st.dataframe(new_df.head(50), use_container_width=True)