import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

MODEL_PATH = "fake_news_model.joblib"
TRUE_CSV = "True.csv"
FAKE_CSV = "Fake.csv"


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_df=0.7,
            ngram_range=(1, 2)
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )),
    ])


def load_training_data(true_path=TRUE_CSV, fake_path=FAKE_CSV):
    if not (os.path.exists(true_path) and os.path.exists(fake_path)):
        raise FileNotFoundError(
            "Training data not found. Place True.csv and Fake.csv in the same folder."
        )

    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)

    df_true["label"] = "REAL"
    df_fake["label"] = "FAKE"

    df = pd.concat([df_true, df_fake], ignore_index=True)

    df["input_text"] = (
        df["title"].astype(str) + " " + df["text"].astype(str)
    ).str.strip()

    df = df.dropna(subset=["input_text", "label"])
    df = df.drop_duplicates(subset=["input_text"])

    return df


def evaluate_model(model, X_val, y_val):
    """Return evaluation metrics + confusion matrix figure."""
    y_pred = model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    report = classification_report(y_val, y_pred, output_dict=False)
    cm = confusion_matrix(y_val, y_pred, labels=["FAKE", "REAL"])

    # ROC-AUC (only if probs exist)
    roc_auc = None
    try:
        probs = model.predict_proba(X_val)
        classes = list(model.classes_)
        fake_idx = classes.index("FAKE")
        roc_auc = roc_auc_score((y_val == "FAKE").astype(int), probs[:, fake_idx])
    except Exception:
        pass

    # Confusion matrix figure
    fig, ax = plt.subplots()
    im = ax.imshow(cm)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["FAKE", "REAL"])
    ax.set_yticklabels(["FAKE", "REAL"])

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix - Fake vs Real")

    # annotate counts
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    fig.colorbar(im, ax=ax)

    return {
        "accuracy": acc,
        "report": report,
        "roc_auc": roc_auc,
        "cm": cm,
        "cm_fig": fig
    }


def train_if_needed():
    """
    Returns a fitted model.
    If model exists, load it.
    Else train + evaluate + save.
    """
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            return model, "Loaded existing model.", None
        except Exception:
            pass

    df = load_training_data()
    X = df["input_text"].values
    y = df["label"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_val, y_val)

    joblib.dump(model, MODEL_PATH)
    msg = f"Trained new model (val acc: {metrics['accuracy']:.3f})."

    return model, msg, metrics


def predict_one(model, text: str):
    pred = model.predict([text])[0]

    prob_fake, prob_real = None, None
    try:
        proba = model.predict_proba([text])[0]
        classes = list(model.classes_)
        prob_fake = float(proba[classes.index("FAKE")])
        prob_real = float(proba[classes.index("REAL")])
    except Exception:
        pass

    return pred, prob_fake, prob_real


def batch_predict(model, df: pd.DataFrame, text_col: str = "text"):
    if text_col not in df.columns:
        raise ValueError(f"CSV must contain a '{text_col}' column.")

    texts = df[text_col].astype(str).fillna("")
    preds = model.predict(texts)

    out = pd.DataFrame({text_col: texts, "prediction": preds})

    try:
        proba = model.predict_proba(texts)
        classes = list(model.classes_)
        out["prob_FAKE"] = proba[:, classes.index("FAKE")]
        out["prob_REAL"] = proba[:, classes.index("REAL")]
    except Exception:
        pass

    return out


# ---------------- Streamlit UI ----------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detector (NLP • TF-IDF + Logistic Regression)")

with st.expander("ℹ️ About this demo", expanded=False):
    st.write(
        "This app classifies news text as **FAKE** or **REAL** using TF-IDF + Logistic Regression. "
        "It loads a saved model if available, otherwise trains from `True.csv` and `Fake.csv`."
    )

with st.status("Initializing model...", expanded=False) as status:
    try:
        model, msg, metrics = train_if_needed()
        status.update(label=msg, state="complete")
    except Exception as e:
        status.update(label="Initialization failed.", state="error")
        st.error(str(e))
        st.stop()

st.success("Model is ready ✅")

# ---- NEW: Evaluation section ----
if metrics is not None:
    with st.expander("📊 Model evaluation (validation set)", expanded=False):
        st.write(f"**Accuracy:** {metrics['accuracy']:.4f}")

        if metrics["roc_auc"] is not None:
            st.write(f"**ROC-AUC:** {metrics['roc_auc']:.4f}")

        st.text("Classification Report:")
        st.text(metrics["report"])

        st.pyplot(metrics["cm_fig"])


st.subheader("Check a headline or article")

user_text = st.text_area(
    "Paste any headline or paragraph below:",
    height=150,
    placeholder="e.g., Government announces new policy to support small businesses..."
)

col1, col2 = st.columns([1, 1])

with col1:
    predict_btn = st.button("Predict")

with col2:
    clear_btn = st.button("Clear")

if clear_btn:
    st.rerun()

if predict_btn:
    if not user_text or len(user_text.strip()) < 10:
        st.warning("Please enter at least one full sentence.")
    else:
        label, p_fake, p_real = predict_one(model, user_text.strip())

        if label == "FAKE":
            st.error(f"Prediction: **{label}**")
        else:
            st.success(f"Prediction: **{label}**")

        if p_fake is not None and p_real is not None:
            st.write("**Confidence:**")
            st.progress(int(p_fake * 100), text=f"FAKE: {p_fake:.3f}")
            st.progress(int(p_real * 100), text=f"REAL: {p_real:.3f}")


st.divider()
st.subheader("Batch classify a CSV (optional)")
st.caption("Upload a CSV with a **`text`** column to get predictions.")

csv_file = st.file_uploader("Choose CSV", type=["csv"])

if csv_file is not None:
    try:
        df_in = pd.read_csv(csv_file)
        st.write("Preview:", df_in.head())

        if st.button("Run batch prediction"):
            df_out = batch_predict(model, df_in, text_col="text")
            st.write("Results (first 20):", df_out.head(20))

            st.download_button(
                label="Download predictions CSV",
                data=df_out.to_csv(index=False).encode("utf-8"),
                file_name="batch_predictions.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(str(e))
