import cv2
import os
import numpy as np

# Create LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Dataset folder
dataset_path = "dataset"

faces = []
ids = []

for folder in os.listdir(dataset_path):
    if not folder.startswith("user_"):
        continue

    user_id = int(folder.split("_")[1])
    user_path = os.path.join(dataset_path, folder)

    for image in os.listdir(user_path):
        img_path = os.path.join(user_path, image)

        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue

        faces.append(gray)
        ids.append(user_id)

# Train and save model
print("Training model...")
recognizer.train(faces, np.array(ids))
recognizer.save("trainer.yml")
print("faces : ", faces)
print("ids : ", ids)
print("Model trained successfully")
