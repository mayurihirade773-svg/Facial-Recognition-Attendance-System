import cv2
import json
import csv
import os
from datetime import datetime

# File paths
CASCADE_PATH = "haarcascade_frontalface_default.xml"
MODEL_PATH = "models/face_model.xml"
LABEL_PATH = "models/labels.json"
ATT_FILE = "attendance.csv"
USERS_FILE = "users.csv"

# Load users from users.csv
def load_users():
    users = {}
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header if exist
            for row in reader:
                if len(row) >= 2:
                    users[row[0]] = row[1]
    return users

# Mark attendance
def mark_attendance(uid, name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    with open(ATT_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([uid, name, date, time, "Present"])

# MAIN PROGRAM
def main():

    # Load label mapping (label → user_id)
    with open(LABEL_PATH, "r") as f:
        label_map = json.load(f)

    # Load users.csv (user_id → name)
    users = load_users()

    # Load model
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    # Load Haar Cascade
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    # Start camera
    cam = cv2.VideoCapture(0)
    print("Starting attendance... Press q to exit.")

    while True:
        ret, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face)

            # Convert label to string
            label_str = str(label)

            # Get user_id safely
            user_id = label_map.get(label_str, "Unknown")

            # Get name safely
            name = users.get(user_id, "Unknown")

            # If recognized with good confidence
            if confidence < 80 and name != "Unknown":
                mark_attendance(user_id, name)
                text = f"{name}"
                color = (0, 255, 0)
            else:
                text = "Unknown"
                color = (0, 0, 255)

            # Draw rectangle & text
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
