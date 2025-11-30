from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")


results = model("media/testimages/amanita-gemmata1.jpg")

results[0].show()
