from ultralytics import YOLO


model = YOLO("yolo11n.pt")


results = model(source=0,
                show=True,
                device="cpu")




results[0].show()

for box in results[0].boxes:
    cls = int(box.cls)
    label = model.names[cls]
    conf = float(box.conf)
    print(f"{label}: {conf:.2f}")
