from ultralytics import YOLO

model = YOLO('runs/best.pt')

model.predict(
    source='data/dataset/images/val',
    save=True,
    conf=0.25
)
# annotated predictions land in runs/detect/predict/