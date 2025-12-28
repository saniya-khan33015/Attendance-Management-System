import cv2
import numpy as np
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
ids = []

for file in os.listdir("dataset"):
    path = os.path.join("dataset", file)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    id = int(file.split(".")[1])
    detected = detector.detectMultiScale(img)

    for (x, y, w, h) in detected:
        faces.append(img[y:y+h, x:x+w])
        ids.append(id)

if len(faces) == 0:
    print("❌ No faces found. Capture images again.")
else:
    recognizer.train(faces, np.array(ids))
    recognizer.save("trainer.yml")
    print("✅ Training successful")
