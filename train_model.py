import cv2
import os
import numpy as np
import json

DATASET_DIR = "dataset"
MODEL_DIR = "models"

def train_model():

    faces = []
    labels = []

    # Read dataset folder
    for user_id in os.listdir(DATASET_DIR):

        user_folder = os.path.join(DATASET_DIR, user_id)

        if not os.path.isdir(user_folder):
            continue

        for img_name in os.listdir(user_folder):
            img_path = os.path.join(user_folder, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            # Skip unreadable images
            if img is None:
                continue

            faces.append(img)
            labels.append(int(user_id))

    # Check if images exist
    if len(faces) == 0:
        print("❌ No images found in dataset!")
        return

    print("Training model... Please wait...")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))

    os.makedirs(MODEL_DIR, exist_ok=True)
    recognizer.write(os.path.join(MODEL_DIR, "face_model.xml"))

    # Also save labels.json automatically
    label_map = {str(lbl): str(lbl) for lbl in set(labels)}

    with open(os.path.join(MODEL_DIR, "labels.json"), "w") as f:
        json.dump(label_map, f, indent=4)

    print("✔ Model trained successfully!")
    print("✔ Saved: models/face_model.xml")
    print("✔ Saved: models/labels.json")

train_model()
