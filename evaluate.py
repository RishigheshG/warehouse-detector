from ultralytics import YOLO

model = YOLO("runs/best.pt")
metrics = model.val(data="data/dataset/data.yaml")

print(metrics.box.map)
print(metrics.box.map50)
print(metrics.box.maps)
