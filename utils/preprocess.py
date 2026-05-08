import numpy as np

def preprocess(image):
    image = image.resize((224, 224))
    # ensure float32 dtype matches model training preprocessing
    image = np.array(image).astype(np.float32) / 255.0
    return np.expand_dims(image, axis=0)