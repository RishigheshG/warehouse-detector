from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.train(
    data='data/dataset/data.yaml',
    epochs=5,
    imgsz=640,
    batch=8,
    name='sanity_check'
)