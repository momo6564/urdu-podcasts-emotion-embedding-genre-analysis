
import json
import time

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import plotly.express as px

from pathlib import Path
from transformers import AutoTokenizer, AutoModel

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Urdu Podcast Emotion Analyzer",
    page_icon="🎙️",
    layout="wide"
)


class EmotionMLP(nn.Module):

    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_models():

    with open(BASE / "config.json") as f:
        config = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(
        config["encoder"]
    )

    encoder = AutoModel.from_pretrained(
        config["encoder"]
    )

    classifier = EmotionMLP(
        config["input_dim"],
        config["num_classes"]
    )

    classifier.load_state_dict(
        torch.load(
            BASE / "emotion_model.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    mean = torch.tensor(
        np.load(BASE / "train_mean.npy"),
        dtype=torch.float32
    )

    encoder.eval()
    classifier.eval()

    return tokenizer, encoder, classifier, mean, config


def predict_emotions(texts, progress):

    tokenizer, encoder, classifier, mean, config = (
        load_models()
    )

    batch_size = config["batch_size"]
    probabilities = []

    with torch.inference_mode():

        for start in range(0, len(texts), batch_size):

            batch = texts[start:start + batch_size]

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=config["max_length"],
                return_tensors="pt"
            )

            output = encoder(**inputs)

            token_embeddings = output.last_hidden_state

            mask = inputs["attention_mask"].unsqueeze(-1)

            # Attention-mask-aware mean pooling
            embeddings = (
                token_embeddings * mask
            ).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

            # Same preprocessing as training
            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1
            )

            embeddings = F.normalize(
                embeddings - mean,
                p=2,
                dim=1
            )

            logits = classifier(embeddings)

            probs = torch.softmax(
                logits,
                dim=1
            ).numpy()

            probabilities.append(probs)

            progress.progress(
                min((start + len(batch)) / len(texts), 1.0)
            )

    probs = np.concatenate(probabilities)

    classes = config["classes"]

    predictions = [
        classes[i] for i in probs.argmax(axis=1)
    ]

    return predictions, probs.max(axis=1), classes


st.title("Urdu Podcast Emotion Analyzer")

st.caption(
    "Deep Learning Course Project — FAST-NUCES"
)

st.markdown(
    "Upload a transcribed Urdu podcast episode to "
    "analyze emotions and visualize their changes over time."
)

st.sidebar.header("About the model")

st.sidebar.write(
    "Multilingual XLM-R embeddings with a trained "
    "MLP emotion classifier."
)

st.sidebar.write(
    "Seven supported emotion categories: "
    "neutral, anger, happy, sad, fear, surprise and disgust."
)

st.sidebar.warning(
    "Research prototype. Predictions are imperfect, "
    "particularly for rare emotions."
)

uploaded = st.file_uploader(
    "Upload podcast CSV",
    type=["csv"]
)

if uploaded is not None:

    try:
        data = pd.read_csv(uploaded)

    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

    required = {"start_s", "transcript"}

    missing = required - set(data.columns)

    if missing:

        st.error(
            "Missing required columns: "
            + ", ".join(sorted(missing))
        )

        st.stop()

    if data.empty:
        st.error("The uploaded CSV contains no clips.")
        st.stop()

    data = data.copy()

    data["start_s"] = pd.to_numeric(
        data["start_s"],
        errors="coerce"
    )

    invalid = (
        data["start_s"].isna()
        | (data["start_s"] < 0)
        | data["transcript"].isna()
        | data["transcript"].astype(str).str.strip().eq("")
    )

    if invalid.any():

        st.warning(
            f"Removing {invalid.sum()} invalid rows."
        )

        data = data.loc[~invalid].copy()

    if data.empty:
        st.error("No valid clips remain.")
        st.stop()

    data = data.sort_values(
        "start_s"
    ).reset_index(drop=True)

    st.success(
        f"Loaded {len(data)} valid clips."
    )

    st.dataframe(data.head(), use_container_width=True)

    if st.button(
        "Analyze podcast",
        type="primary"
    ):

        start_time = time.perf_counter()

        with st.spinner("Loading models..."):
            load_models()

        inference_start = time.perf_counter()

        progress = st.progress(0)

        predictions, confidence, classes = predict_emotions(
            data["transcript"].astype(str).tolist(),
            progress
        )

        data["predicted_emotion"] = predictions
        data["confidence"] = confidence

        data["minute"] = data["start_s"] / 60

        data["time_bin"] = (
            data["minute"] // 5
        ).astype(int) * 5

        inference_time = (
            time.perf_counter() - inference_start
        )

        total_time = time.perf_counter() - start_time

        st.session_state["results"] = data
        st.session_state["classes"] = classes
        st.session_state["inference_time"] = inference_time
        st.session_state["total_time"] = total_time
        st.session_state["upload_bytes"] = uploaded.getvalue()

    if (
        "results" in st.session_state
        and st.session_state.get("upload_bytes")
            == uploaded.getvalue()
    ):

        result = st.session_state["results"]

        classes = st.session_state["classes"]

        dominant = result[
            "predicted_emotion"
        ].value_counts().idxmax()

        a, b, c, d = st.columns(4)

        a.metric("Clips", len(result))

        b.metric(
            "Dominant emotion",
            dominant.capitalize()
        )

        c.metric(
            "Inference time",
            f"{st.session_state['inference_time']:.2f}s"
        )

        d.metric(
            "Total time",
            f"{st.session_state['total_time']:.2f}s"
        )

        st.subheader("Overall emotion distribution")

        distribution = result[
            "predicted_emotion"
        ].value_counts().reindex(
            classes, fill_value=0
        ).reset_index()

        distribution.columns = [
            "Emotion", "Clips"
        ]

        fig = px.bar(
            distribution,
            x="Emotion",
            y="Clips",
            color="Emotion"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Emotion trends over time")

        trends = pd.crosstab(
            result["time_bin"],
            result["predicted_emotion"],
            normalize="index"
        ).reindex(
            columns=classes,
            fill_value=0
        ) * 100

        trends = trends.reset_index().melt(
            id_vars="time_bin",
            var_name="Emotion",
            value_name="Percentage"
        )

        trend_fig = px.line(
            trends,
            x="time_bin",
            y="Percentage",
            color="Emotion",
            markers=True,
            labels={
                "time_bin": "Podcast time (minutes)"
            }
        )

        st.plotly_chart(
            trend_fig,
            use_container_width=True
        )

        st.subheader("Per-clip emotion timeline")

        timeline = px.scatter(
            result,
            x="minute",
            y="predicted_emotion",
            color="predicted_emotion",
            hover_data=["confidence", "transcript"],
            labels={
                "minute": "Podcast time (minutes)",
                "predicted_emotion": "Emotion"
            }
        )

        st.plotly_chart(
            timeline,
            use_container_width=True
        )

        st.subheader("Clip-level predictions")

        st.dataframe(
            result[[
                "start_s",
                "transcript",
                "predicted_emotion",
                "confidence"
            ]],
            use_container_width=True
        )

        st.download_button(
            label="Download predictions as CSV",
            data=result.to_csv(index=False).encode("utf-8-sig"),
            file_name="emotion_predictions.csv",
            mime="text/csv"
        )

        st.caption(
            "Confidence values are model softmax scores, "
            "not calibrated probabilities of correctness."
        )

else:

    st.info(
        "Upload a CSV containing start_s and transcript columns."
    )
