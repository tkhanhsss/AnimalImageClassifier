from fastapi import FastAPI, UploadFile, File
from PIL import Image
import tensorflow as tf
from utils.preprocess import preprocess
from labels import classes, vietnamese_classes

app = FastAPI()

model = tf.keras.models.load_model("model/animal_image_classifier.keras")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    image = preprocess(image)
    preds = model.predict(image)
    pred = int(preds.argmax(axis=1)[0])
    confidence = float(preds[0][pred])

    english_name = classes[pred]
    result = {
        "class": english_name,
        "class_vi": vietnamese_classes.get(english_name, english_name),
        "confidence": confidence,
    }

    print(f"PREDICT RESULT: {result}")

    return result