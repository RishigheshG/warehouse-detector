import gradio as gr
from ultralytics import YOLO

model = YOLO('runs/detect/warehouse_v1/weights/best.pt')

def detect(image):
    results = model(image)
    return results[0].plot() # type: ignore

demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type='numpy'),
    outputs=gr.Image(type='numpy'),
    title='Warehouse Item Detector',
    description='Upload a photo of a cluttered bin or shelf to detect boxes, bottles, tools, and more.'
)

demo.launch(share=True)  # share=True gives a public link, valid ~72 hours