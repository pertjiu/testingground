from ultralytics import YOLO
import cv2
import time
import os

model = YOLO("runs/detect/train/weights/best.pt")

save_dir = "media/madeImages"
os.makedirs(save_dir, exist_ok=True)

def take_photo_with_detection():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if not ret:
        print("Kon geen frame krijgen van de camera.")
        return

    results = model(frame)
    detected_frame = results[0].plot()

    filename = os.path.join(save_dir, f"detected_{int(time.time())}.jpg")
    cv2.imwrite(filename, detected_frame)

    print(f"Foto met detectie opgeslagen als: {filename}")

    cap.release()

take_photo_with_detection()
