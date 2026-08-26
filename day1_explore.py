from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model('/Users/rishighesh/Jobs/Skills Lab/warehouse-detector/clutter.jpeg')
results[0].show() # type: ignore
print(results[0].boxes)  # type: ignore # print bounding box coordinates