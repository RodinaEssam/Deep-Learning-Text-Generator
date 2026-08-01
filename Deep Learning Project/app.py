import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization

st.set_page_config(page_title="DL Project GUI", layout="centered")
st.title("Deep Learning Final Project — GUI")

# ---- load meta
with open("artifacts/meta.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
SEQ_LENGTH = int(meta["seq_length"])

# ---- load vectorizer
with open("artifacts/vectorizer_config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)
with open("artifacts/vocab.txt", "r", encoding="utf-8") as f:
    vocab = [line.rstrip("\n") for line in f]

vectorizer = TextVectorization.from_config(cfg)
vectorizer.set_vocabulary(vocab)

def to_fixed_length(token_ids, seq_length: int):
    token_ids = token_ids[-seq_length:]
    if len(token_ids) < seq_length:
        token_ids = [0]*(seq_length-len(token_ids)) + token_ids
    return np.array(token_ids, dtype=np.int32)[None, :]

def sample_from_logits(logits, temperature=1.0):
    logits = logits / max(temperature, 1e-6)
    probs = tf.nn.softmax(logits).numpy()
    return int(np.random.choice(len(probs), p=probs))

def generate_text(model, seed, num_words=40, temperature=1.0):
    seed = str(seed).lower().strip()
    tokens = vectorizer([seed]).numpy()[0].tolist()
    tokens = [t for t in tokens if t != 0]

    for _ in range(num_words):
        x = to_fixed_length(tokens, SEQ_LENGTH)
        y = model.predict(x, verbose=0)   
        last_logits = y[0, -1, :]
        next_id = sample_from_logits(last_logits, temperature)
        tokens.append(next_id)

    words = []
    for tid in tokens:
        if 0 <= tid < len(vocab):
            w = vocab[tid]
            if w and w != "[UNK]":
                words.append(w)
    return " ".join(words)

model_name = st.selectbox(
    "Choose model",
    ["rnn", "rnn_attention", "lstm", "gru"]
)
seed = st.text_area("Seed text", value="harry went to", height=120)

col1, col2, col3 = st.columns(3)
num_words = col1.slider("Words to generate", 5, 200, 40)
temperature = col2.slider("Temperature", 0.1, 2.0, 1.0)
run = col3.button("Generate")

if run:
    model = tf.keras.models.load_model(f"artifacts/{model_name}.keras")
    out = generate_text(model, seed, num_words=num_words, temperature=temperature)
    st.subheader("Output")
    st.write(out)
