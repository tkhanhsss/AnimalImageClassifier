from fastapi import FastAPI, UploadFile, File
from PIL import Image
import tensorflow as tf
from utils.preprocess import preprocess
from labels import classes

app = FastAPI()

model = tf.keras.models.load_model("model/animal_image_classifier.keras")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    image = preprocess(image)
    preds = model.predict(image)
    pred = int(preds.argmax(axis=1)[0])
    confidence = float(preds[0][pred])

    # extra debug info to diagnose repeating predictions
    top_idx = preds[0].argsort()[-5:][::-1]
    top_scores = preds[0][top_idx]
    top_classes = [classes[i] for i in top_idx]

    print(f"DEBUG: Predictions shape: {preds.shape}")
    print(f"DEBUG: preds dtype: {preds.dtype}, min: {preds.min()}, max: {preds.max()}, sum: {preds.sum()}")
    print(f"DEBUG: Top 5 indices: {top_idx}")
    print(f"DEBUG: Top 5 classes: {top_classes}")
    print(f"DEBUG: Top 5 scores: {top_scores}")
    print(f"DEBUG: Predicted class: {classes[pred]} with confidence: {confidence}")

    top5 = [{"class": top_classes[i], "score": float(top_scores[i])} for i in range(len(top_classes))]

    return {"class": classes[pred], "confidence": confidence, "top5": top5}