# Warehouse Item Detector

A custom object detector for cluttered warehouse bins. YOLOv8n fine-tuned on 172
hand-labeled images from the [Amazon Bin Image Dataset](https://registry.opendata.aws/amazon-bin-imagery/),
with a Gradio demo for uploading a photo and getting back annotated detections.

Six classes: `Label`, `QR Code`, `Box`, `Bottle`, `Packet`, `Book`.

## Pipeline

```
downlaod_bins.py  →  CVAT labeling  →  split_dataset.py  →  model_training.ipynb  →  evaluate.py / inspect_predictions.py  →  app.py
   (data/raw)         (YOLO .txt)       (train/val 80-20)      (Colab, 80 epochs)              (metrics, visual check)        (Gradio)
```

| File | What it does |
| --- | --- |
| [downlaod_bins.py](downlaod_bins.py) | Samples random bin IDs from the public S3 bucket, keeps images whose metadata reports 3–10 items, saves to `data/raw/` (250 target, 225 downloaded). |
| [day1_explore.py](day1_explore.py) | Baseline sanity check — runs stock COCO `yolov8n.pt` on `clutter.jpeg` to see what a pretrained model does out of the box. |
| [split_dataset.py](split_dataset.py) | Walks the CVAT export for `.txt` labels, shuffles with `seed=42`, copies image/label pairs into `data/dataset/{images,labels}/{train,val}` at an 80/20 split. |
| [train_sanity.py](train_sanity.py) | 5-epoch local run to confirm the dataset wiring is correct before spending time on a real train. |
| [model_training.ipynb](model_training.ipynb) | The actual training run (Google Colab): upload `dataset.zip`, 80 epochs, `imgsz=640`, `batch=16`, `patience=15`. |
| [evaluate.py](evaluate.py) | Validates the trained weights against `data.yaml`, prints mAP50-95 / mAP50 / per-class mAP. |
| [inspect_predictions.py](inspect_predictions.py) | Predicts over the val split at `conf=0.25` and writes annotated images to `runs/detect/predict/`. |
| [app.py](app.py) | Gradio image-in / image-out demo with a public share link. |

## Dataset

- **Source:** `aft-vbi-pds` S3 bucket (bin images + per-bin item metadata).
- **Labeling:** CVAT, exported in YOLO format (`data/dataset/annotated-data/`).
- **Split:** 137 train / 35 val images.
- **Instances by class:** Box 174, QR Code 106, Label 98, Packet 66, Book 45, Bottle 15.

`data/raw/` is gitignored; re-create it with `python downlaod_bins.py`. `data/dataset.zip`
is the packaged split that gets uploaded to Colab.

## Results

Best epoch 21 of 36 (early stopping at patience 15), validated on the 35-image val split:

| Class | Images | Instances | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| **all** | 35 | 107 | 0.708 | 0.577 | 0.562 | 0.392 |
| Label | 25 | 27 | 0.793 | 0.852 | 0.882 | 0.613 |
| QR Code | 25 | 28 | 0.836 | 0.929 | 0.926 | 0.589 |
| Box | 22 | 31 | 0.495 | 0.516 | 0.413 | 0.266 |
| Bottle | 1 | 1 | 0.897 | 1.000 | 0.995 | 0.796 |
| Packet | 11 | 18 | 0.229 | 0.167 | 0.157 | 0.086 |
| Book | 2 | 2 | 1.000 | 0.000 | 0.000 | 0.000 |

The rigid, high-contrast classes (Label, QR Code) learn well. Box and Packet are much
weaker — they are deformable, often occluded behind bin mesh, and overlap heavily.
Bottle and Book have too few val instances for their numbers to mean much; both are
label-count problems, not model problems. The obvious next step is more labeled data
for the four weak classes rather than a bigger backbone.

Curves and confusion matrices are in `runs/detect/val/`; annotated val predictions in
`runs/detect/predict/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install ultralytics gradio requests
```

Built against Python 3.13, `ultralytics` 8.4.128, `gradio` 6.26.0, `torch` 2.13.0.

## Running

```bash
python downlaod_bins.py         # fetch raw bin images
python split_dataset.py         # build the train/val split
python train_sanity.py          # optional 5-epoch smoke test
python evaluate.py              # metrics for the trained weights
python inspect_predictions.py   # write annotated val predictions
python app.py                   # launch the Gradio demo
```

Training itself runs in [model_training.ipynb](model_training.ipynb) on Colab — CPU
training locally took ~1.3 hours for 36 epochs.

## Weights

The trained checkpoint downloaded from Colab lives at `runs/best.pt`. Note that
[app.py:4](app.py#L4) currently loads `runs/detect/warehouse_v1/weights/best.pt`, the
Colab-side path, which does not exist locally — point it at `runs/best.pt` (as
`evaluate.py` and `inspect_predictions.py` already do) to run the demo.

`yolov8n.pt` is the stock COCO checkpoint used as the fine-tuning starting point.
Per `.gitignore`, weights under `runs/*/weights/` are not tracked.
