from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from model import load_model, predict

app = FastAPI(title="Fashion Classifier API")


@app.get("/health")
def health():
    load_model()
    return {"status": "ok"}


@app.post("/predict")
def classify(file: UploadFile):
    try:
        img = Image.open(file.file)
        img.load()
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(400, "File is not a readable image")
    probs = predict(img)
    label = max(probs, key=probs.get)
    return {"label": label, "confidence": probs[label], "probabilities": probs}
