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

    return {"class": classes[pred], "confidence": confidence}