import cv2
import os

# Create dataset folder if not exists
os.makedirs("dataset", exist_ok=True)

user_id = input("Enter User ID: ")
name = input("Enter Name: ")

user_folder = f"dataset/{user_id}"
os.makedirs(user_folder, exist_ok=True)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Start camera
cap = cv2.VideoCapture(0)

# Increase resolution for clear images
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

count = 0
print("📸 Capturing 50 high-quality images…")

while count < 50:
    ret, frame = cap.read()
    if not ret:
        continue

    # Convert to Gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Improve brightness
    gray = cv2.equalizeHist(gray)

    # Detect face
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    if len(faces) == 0:
        cv2.imshow("Capturing Faces", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        # Sharpen image
        kernel = [[0, -1, 0],
                  [-1, 5, -1],
                  [0, -1, 0]]
        kernel = cv2.UMat(kernel)
        face = cv2.filter2D(face, -1, kernel)

        # Save Image
        cv2.imwrite(f"{user_folder}/{user_id}_{count}.jpg", face)
        count += 1

        # Show progress
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, f"{count}/50", (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Capturing Faces", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("✔ DONE! 50 clear images saved successfully.")
