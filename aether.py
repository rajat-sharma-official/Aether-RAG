# Copyright (c) 2025 Rajat Sharma
# All rights reserved.
# Unauthorized use, copying, or modification is prohibited.

import os
import time
import requests
import numpy as np
import streamlit as st
from PyPDF2 import PdfReader
from dotenv import load_dotenv
import faiss

load_dotenv()

GROQ_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

if not GROQ_KEY or not HF_TOKEN:
    st.error("Missing API keys in .env!")
    st.stop()


def embed_texts(texts):
    url = "https://router.huggingface.co/hf-inference/models/BAAI/bge-small-en-v1.5"
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    vectors = []

    for t in texts:
        for _ in range(3):
            try:
                r = requests.post(url, headers=headers, json={"inputs": t}, timeout=30)

                if r.status_code == 503:
                    time.sleep(1)
                    continue

                if r.status_code != 200:
                    time.sleep(1)
                    continue

                out = r.json()

                if isinstance(out, list):
                    vec = np.array(out[0] if isinstance(out[0], list) else out, dtype="float32")
                    vectors.append(vec)
                    break

                if isinstance(out, dict) and "data" in out:
                    vec = np.array(out["data"][0]["embedding"], dtype="float32")
                    vectors.append(vec)
                    break

            except:
                time.sleep(1)

        else:
            st.error("Failed to embed text.")
            st.stop()

    return vectors


def groq_chat(prompt, temperature=0.2, model="llama-3.3-70b-versatile"):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"}

    try:
        r = requests.post(
            url,
            headers=headers,
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature},
            timeout=30,
        )

        if r.status_code != 200:
            return "Groq API error."

        return r.json()["choices"][0]["message"]["content"]

    except:
        return "Groq API error."


def extract_text(file):
    try:
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except:
        return None


st.set_page_config(page_title="Aether", page_icon="🌙", layout="wide")
st.title("Aether v0.1 Alpha")

with st.sidebar:
    st.header("My Notes")
    file = st.file_uploader("Upload PDF", type="pdf")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2)
    st.markdown("---")


if not file:
    st.info("Welcome! Upload a PDF to start asking questions.")
    st.stop()


with st.spinner("Extracting text..."):
    full_text = extract_text(file)

if not full_text:
    st.error("Could not extract text.")
    st.stop()

chunk_size = 350
overlap = 60
chunks = []
for i in range(0, len(full_text), chunk_size - overlap):
    c = full_text[i:i + chunk_size].strip()
    if c:
        chunks.append(c)

with st.spinner("Embedding..."):
    vectors = embed_texts(chunks)

dim = len(vectors[0])
index = faiss.IndexFlatL2(dim)
index.add(np.vstack(vectors))

question = st.text_input("Ask Aether:")

if question:
    with st.spinner("Searching..."):
        q_vec = embed_texts([question])[0]
        _, ids = index.search(np.array([q_vec]), k=min(4, len(chunks)))
        context = "\n\n".join(chunks[i] for i in ids[0])

    with st.spinner("Generating answer..."):
        output = groq_chat(
            f"Use only the context below.\n\nContext:\n{context}\n\nQuestion: {question}",
            temperature=temperature,
        )

    st.subheader("Answer")
    st.write(output)

    with st.expander("Retrieved context"):
        st.text(context)
