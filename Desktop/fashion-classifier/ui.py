import os

import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL")  # unset = run the model inside Streamlit

st.title("👟 Fashion Item Classifier")
st.caption("A CNN that recognises 10 clothing types. Best with one centred item on a plain background.")

file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
if file:
    st.image(file, width=250)
    if API_URL:
        try:
            r = requests.post(f"{API_URL}/predict", files={"file": file.getvalue()}, timeout=30)
            r.raise_for_status()
        except requests.RequestException as e:
            st.error(f"API request failed: {e}")
            st.stop()
        probs = r.json()["probabilities"]
    else:
        from model import predict
        probs = predict(Image.open(file))
    top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
    st.subheader(top[0][0])
    for name, p in top:
        st.progress(p, text=f"{name}: {p:.1%}")
