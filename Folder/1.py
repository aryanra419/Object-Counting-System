import ultralytics
from ultralytics import YOLO
model = YOLO("yolov8m.pt")
model.train(data="C:\\Users\\ar543\\OneDrive\\Desktop\\aryanrag\\helmet1\\data.yaml", epochs =1)