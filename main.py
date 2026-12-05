import numpy as np
from PIL import Image, ImageOps
from tf_keras.models import load_model

np.set_printoptions(suppress=True)

model = load_model("keras_model.h5", compile=False)

with open("labels.txt", "r") as f:
    class_names = f.readlines()

data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

image = Image.open("imagen.jpg").convert("RGB")  # <- cambia el nombre
image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)

image_array = np.asarray(image)
data[0] = (image_array.astype(np.float32) / 127.5) - 1

prediction = model.predict(data)
index = np.argmax(prediction)
class_name = class_names[index]
confidence_score = prediction[0][index]

print("Class:", class_name[2:], end="")
print("Confidence Score:", confidence_score)