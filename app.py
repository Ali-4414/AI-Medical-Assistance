
import os
import re
import json
import streamlit as st
import numpy as np
import torch

from torch import nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --------------------------------
# Application configuration
# --------------------------------

st.set_page_config(
    page_title="AI Medical Assistance System",
    page_icon="🩺",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 100

# --------------------------------
# Load saved configuration
# --------------------------------

with open(os.path.join(BASE_DIR, "bilstm_vocab.json"), "r") as f:
    vocab = json.load(f)

with open(os.path.join(BASE_DIR, "label_classes.json"), "r") as f:
    classes = json.load(f)

with open(os.path.join(BASE_DIR, "ensemble_config.json"), "r") as f:
    ensemble_config = json.load(f)

BILSTM_WEIGHT = float(ensemble_config["bilstm_weight"])
BIOBERT_WEIGHT = float(ensemble_config["biobert_weight"])

# --------------------------------
# BiLSTM preprocessing
# --------------------------------

def tokenize(text):
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+", text.lower())

def encode_text(text):
    ids = [vocab.get(word, 1) for word in tokenize(text)][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))

# --------------------------------
# BiLSTM architecture
# --------------------------------

class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        n_classes,
        emb_dim=128,
        hidden=128,
        dropout=0.35
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, emb_dim, padding_idx=0
        )

        self.lstm = nn.LSTM(
            emb_dim,
            hidden,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        emb = self.embedding(x)
        _, (h, _) = self.lstm(emb)
        pooled = torch.cat((h[-2], h[-1]), dim=1)
        return self.fc(self.dropout(pooled))

# --------------------------------
# Load trained models
# --------------------------------

@st.cache_resource
def load_models():

    bilstm_model = BiLSTMClassifier(
        len(vocab),
        len(classes)
    ).to(DEVICE)

    state = torch.load(
        os.path.join(BASE_DIR, "bilstm_model.pth"),
        map_location=DEVICE,
        weights_only=True
    )

    bilstm_model.load_state_dict(state)
    bilstm_model.eval()

    biobert_path = os.path.join(BASE_DIR, "saved_biobert")

    bio_tokenizer = AutoTokenizer.from_pretrained(biobert_path)

    biobert_model = AutoModelForSequenceClassification.from_pretrained(
        biobert_path
    ).to(DEVICE)

    biobert_model.eval()

    if biobert_model.config.num_labels != len(classes):
        raise ValueError("BioBERT and label classes do not match.")

    return bilstm_model, bio_tokenizer, biobert_model

# --------------------------------
# Prediction function
# --------------------------------

def predict_symptoms(text, bilstm_model, bio_tokenizer, biobert_model):

    # BiLSTM prediction
    encoded = encode_text(text)

    x = torch.tensor(
        [encoded],
        dtype=torch.long
    ).to(DEVICE)

    with torch.no_grad():
        bilstm_logits = bilstm_model(x)
        bilstm_probs = torch.softmax(bilstm_logits, dim=1)

    # BioBERT prediction
    bio_inputs = bio_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    )

    bio_inputs = {
        key: value.to(DEVICE)
        for key, value in bio_inputs.items()
    }

    with torch.no_grad():
        bio_outputs = biobert_model(**bio_inputs)
        biobert_probs = torch.softmax(
            bio_outputs.logits,
            dim=1
        )

    # Weighted ensemble
    combined_probs = (
        BILSTM_WEIGHT * bilstm_probs +
        BIOBERT_WEIGHT * biobert_probs
    )

    bilstm_id = int(bilstm_probs.argmax(dim=1).item())
    biobert_id = int(biobert_probs.argmax(dim=1).item())
    combined_id = int(combined_probs.argmax(dim=1).item())

    return {
        "bilstm": classes[bilstm_id],
        "biobert": classes[biobert_id],
        "combined": classes[combined_id],
        "bilstm_score": float(bilstm_probs[0, bilstm_id].item()),
        "biobert_score": float(biobert_probs[0, biobert_id].item()),
        "combined_score": float(combined_probs[0, combined_id].item())
    }

# --------------------------------
# Emergency warning detection
# --------------------------------

EMERGENCY_TERMS = [
    "severe difficulty breathing",
    "cannot breathe",
    "can't breathe",
    "severe chest pain",
    "chest pain",
    "unconscious",
    "loss of consciousness",
    "not waking up",
    "sudden loss of consciousness"
]

def check_emergency(text):
    lower_text = text.lower()
    return any(term in lower_text for term in EMERGENCY_TERMS)

# --------------------------------
# Streamlit user interface
# --------------------------------

st.title("🩺 AI-Based Personalized Medical Assistance System")

st.caption("Educational symptom classification prototype")

st.write(
    "Enter a description of symptoms to explore the "
    "classification results from two trained AI models."
)

st.info(
    "Example: I have a headache and fever."
)

symptoms = st.text_area(
    "Describe your symptoms:",
    placeholder="Write your symptoms here...",
    height=130
)

if st.button("Analyze Symptoms", type="primary"):

    if not symptoms.strip():
        st.warning("Please enter your symptoms.")

    elif len(tokenize(symptoms)) < 2:
        st.warning(
            "Please enter a more detailed symptom description."
        )

    else:
        try:
            with st.spinner("Analyzing symptoms with trained models..."):

                bilstm_model, bio_tokenizer, biobert_model = load_models()

                result = predict_symptoms(
                    symptoms,
                    bilstm_model,
                    bio_tokenizer,
                    biobert_model
                )

            st.subheader("Prediction Results")

            st.write(
                "**BiLSTM prediction:**",
                result["bilstm"]
            )

            st.write(
                "**BioBERT prediction:**",
                result["biobert"]
            )

            st.success(
                f"Combined model classification: {result['combined']}"
            )

            st.subheader("Model Scores")

            st.write(
                f"BiLSTM score: {result['bilstm_score']:.2%}"
            )

            st.write(
                f"BioBERT score: {result['biobert_score']:.2%}"
            )

            st.write(
                f"Combined score: {result['combined_score']:.2%}"
            )

            st.caption(
                "These scores represent model output confidence, "
                "not the probability of having a disease."
            )

            if result["combined_score"] < 0.50:
                st.warning(
                    "The model's classification score is low. "
                    "A reliable classification may not be possible."
                )

            if check_emergency(symptoms):
                st.error(
                    "Emergency warning: Your description contains "
                    "a possible emergency warning sign. Seek "
                    "immediate medical assistance. Do not wait "
                    "for an AI prediction."
                )

        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)

# --------------------------------
# Medical safety information
# --------------------------------

st.divider()

st.subheader("Emergency Guidance")

st.write(
    "Seek immediate medical assistance for severe difficulty "
    "breathing, severe chest pain, sudden loss of consciousness, "
    "or other potentially life-threatening symptoms."
)

st.subheader("About This System")

st.write(
    "This application uses a trained BiLSTM model and a fine-tuned "
    "BioBERT model to classify symptom descriptions into disease "
    "categories represented in the training dataset."
)

st.warning(
    "This is an educational AI prototype, not a medical diagnosis. "
    "Predictions may be incorrect. Do not use model outputs to "
    "make treatment or medication decisions. Consult a qualified "
    "healthcare professional."
)
